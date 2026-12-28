"""Chatty streaming speech pipeline: front-end -> Silero VAD -> segment ASR (GigaAM-v4 RU+EN) -> keywords,
language, end-of-turn, addressed. Audio is fed in 32 ms chunks; every decision time is taken from a simulated
real-time clock: clock = max(clock, arrival time of the chunk) + measured compute time of the work done for it."""
import os, re, sys, time, numpy as np, onnxruntime as ort
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from frontend import FrontEnd
from asr_models import make_recognizer
MODELS = os.path.join(os.path.dirname(HERE), 'models')
SR = 16000; CH = 512                     # 32 ms chunk = Silero window
STOP_WORDS = {'стоп', 'стой', 'хватит', 'stop'}
CHATTY_RE = re.compile(r'^(chatty|chatti|chaty|chati|чатти|чати|чаттi)$')


def words(t):
    t = (t or '').lower().replace('ё', 'е')
    return re.sub(r"[^\w\s']", ' ', t).split()


class SileroVAD:
    def __init__(self, threads=1):
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        self.s = ort.InferenceSession(os.path.join(MODELS, 'silero_vad.onnx'), so, providers=['CPUExecutionProvider'])
        self.reset()

    def reset(self):
        self.h = np.zeros((2, 1, 64), np.float32); self.c = np.zeros((2, 1, 64), np.float32)

    def __call__(self, x):
        p, self.h, self.c = self.s.run(None, {'x': x.reshape(1, -1).astype(np.float32), 'h': self.h, 'c': self.c})
        return float(p[0, 0])


DEFAULT_FE = dict(beam=os.path.join(MODELS, 'beam_gev.npz'), calib=os.path.join(MODELS, 'aec_calib_gev.npz'), ns=False, res_over=1.0)


class Pipeline:
    def __init__(self, asr='giga4', threads=2, fe_kwargs=None, on=0.5, off=0.35, min_speech=0.12, sil_punct=0.3,
                 sil_default=0.5, pre_pad=0.4, echo_gate_db=-10.0, vad_gain=4.0, max_seg=12.0, turn_gap=1.2, floor_win=3.0, floor_pct=10, floor_margin_db=3.0, hotwords_score=1.0):
        hw = os.path.join(MODELS, 'stop_hotwords.txt') if hotwords_score > 0 else ''
        self.rec = make_recognizer(asr, threads=threads)                      # greedy, fast: every decode
        self.rec_kw = make_recognizer(asr, threads=threads, hotwords_file=hw, hotwords_score=hotwords_score) if hw else None
        self.kw_max_s = 2.0   # short (command-like) spans are decoded with stop-word biasing (beam search)
        self.fe_kwargs = dict(DEFAULT_FE if fe_kwargs is None else fe_kwargs)
        self.vad = SileroVAD()
        self.on, self.off, self.min_speech = on, off, min_speech
        self.sil_punct, self.sil_default, self.pre_pad = sil_punct, sil_default, pre_pad
        self.echo_gate_db, self.vad_gain, self.max_seg, self.turn_gap = echo_gate_db, vad_gain, max_seg, turn_gap
        self.floor_n, self.floor_pct, self.floor_margin = int(floor_win * SR / CH), floor_pct, floor_margin_db

    def decode(self, audio):
        rec = self.rec_kw if (self.rec_kw is not None and len(audio) <= self.kw_max_s * SR) else self.rec
        s = rec.create_stream(); s.accept_waveform(SR, audio.astype(np.float32)); rec.decode_stream(s)
        return s.result.text.strip()

    def run(self, x, keep_audio=False):
        """x: (T, 6) float array (board channel order). Returns dict with the predictions row and segment list."""
        fe = FrontEnd(**self.fe_kwargs); self.vad.reset()
        lat = fe.N - fe.H + fe.D                       # algorithmic front-end delay, samples
        T = len(x); pad = (-T) % CH
        xx = np.concatenate([x, np.zeros((pad + lat + CH, x.shape[1]))])
        out = np.zeros(len(xx)); echo_db = []
        clock = 0.0; t_fe = t_vad = t_asr = 0.0
        segs = []; cur = None; hist = []
        nchunks = len(xx) // CH
        for ci in range(nchunks):
            arrive = (ci + 1) * CH / SR                 # time when this chunk is complete at the mic
            t0 = time.perf_counter()
            ys = []; er = []
            for j in range(CH // fe.H):
                blk = xx[ci * CH + j * fe.H: ci * CH + (j + 1) * fe.H]
                ys.append(fe.process(blk)); pe, R, po, sx = fe.last_diag
                er.append((po, R * (1.0 if fe.res else 1.0), pe))
            y = np.concatenate(ys)
            t1 = time.perf_counter()
            # output sample k of this chunk corresponds to input time (ci*CH + k - lat)
            o0 = ci * CH - lat
            if o0 >= 0:
                out[o0:o0 + CH] = y
            p = self.vad(np.clip(y * self.vad_gain, -1, 1))   # fixed gain: the raw mics are quiet (-35 dBFS speech)
            # level gate against a running floor (handles continuous babble where the VAD never drops)
            e_db = 10 * np.log10(np.mean(y ** 2) + 1e-12); hist.append(e_db)
            if len(hist) > self.floor_n: hist.pop(0)
            floor = np.percentile(hist, self.floor_pct) if len(hist) >= 8 else -70.0
            if e_db < floor + self.floor_margin:
                p = min(p, self.off - 1e-3)
            t2 = time.perf_counter()
            pe_sum = sum(e[2] for e in er) + 1e-12; R_sum = sum(e[1] for e in er)
            edb = 10 * np.log10(max(pe_sum - R_sum, 1e-12) / (R_sum + 1e-12)) if R_sum > 0 else 30.0
            t_out = max(0.0, (ci * CH - lat) / SR)    # start time (file time) of this output chunk
            clock = max(clock, arrive) + (t2 - t0); t_fe += t1 - t0; t_vad += t2 - t1
            # ---- segment state machine on VAD probability
            if cur is None:
                if p >= self.on:
                    cur = dict(start=t_out, last_speech=t_out + CH / SR, edb=[edb], spec=None, pause_from=None)
            else:
                if p >= self.off:
                    cur['last_speech'] = t_out + CH / SR; cur['edb'].append(edb); cur['pause_from'] = None
                    cur['spec'] = None
                    if t_out - cur['start'] > self.max_seg:     # force a cut on very long segments
                        cur['pause_from'] = t_out
                else:
                    if cur['pause_from'] is None:
                        cur['pause_from'] = t_out
                    sil = t_out + CH / SR - cur['last_speech']
                    if cur['spec'] is None and cur['last_speech'] - cur['start'] >= self.min_speech:
                        # speculative decode at the start of the pause
                        st0 = cur['start']
                        if segs and segs[-1]['ok_pre'] and cur['start'] - segs[-1]['last_speech'] < self.turn_gap:
                            st0 = segs[-1]['span_start']; cur['merge'] = True      # same turn: decode the whole turn
                        cur['span_start'] = st0
                        a = int(max(0, st0 - self.pre_pad) * SR); b = int(min(t_out + CH / SR, cur['last_speech'] + 0.15) * SR)
                        ta = time.perf_counter(); txt = self.decode(out[a:b]); dt = time.perf_counter() - ta
                        clock += dt; t_asr += dt
                        cur['spec'] = dict(text=txt, ready=clock)
                    if cur['spec'] is not None:
                        need = self.sil_punct if re.search(r'[.!?…]\s*$', cur['spec']['text']) else self.sil_default
                        if sil >= need:
                            cur['eos'] = clock; cur['ok_pre'] = bool(words(cur['spec']['text'])) and float(np.median(cur['edb'])) >= self.echo_gate_db
                            if cur.get('merge') and cur['ok_pre']:
                                prev = segs.pop(); cur['first_eos'] = prev.get('first_eos', prev['eos'])
                            segs.append(cur); cur = None
                    elif sil >= self.sil_default:
                        cur = None                              # too short: ignore
        if cur is not None and cur.get('spec') is None and cur['last_speech'] - cur['start'] >= self.min_speech:
            st0 = cur['start']
            if segs and segs[-1]['ok_pre'] and cur['start'] - segs[-1]['last_speech'] < self.turn_gap:
                st0 = segs[-1]['span_start']; cur['merge'] = True
            cur['span_start'] = st0
            ta = time.perf_counter(); txt = self.decode(out[int(max(0, st0 - self.pre_pad) * SR):]); dt = time.perf_counter() - ta
            clock += dt; t_asr += dt; cur['spec'] = dict(text=txt, ready=clock)
        if cur is not None and cur.get('spec') is not None:
            cur['eos'] = clock; cur['ok_pre'] = bool(words(cur['spec']['text'])) and float(np.median(cur['edb'])) >= self.echo_gate_db
            if cur.get('merge') and cur['ok_pre']:
                prev = segs.pop(); cur['first_eos'] = prev.get('first_eos', prev['eos'])
            segs.append(cur)
        # ---- accept / reject segments (echo gate)
        acc = []
        for s in segs:
            s['echo_db'] = float(np.median(s['edb']))
            s['text'] = s['spec']['text']; s['text_ready'] = s['spec']['ready']
            s['ok'] = s['ok_pre']
            if s['ok']:
                acc.append(s)
        text = ' '.join(s['text'] for s in acc).strip()
        kws = []; kw_s = ''
        for s in segs:   # stop words count even from echo-gated segments (barge-in must never be lost)
            if not s['ok'] and not (set(words(s['text'])) & STOP_WORDS):
                continue
            ws = set(words(s['text']))
            for w in sorted(ws & STOP_WORDS):
                kws.append(w)
                if kw_s == '':
                    kw_s = round(s['text_ready'], 3)
            if any(CHATTY_RE.match(w) for w in ws):
                kws.append('chatty')
        cyr = len(re.findall('[а-яё]', text.lower())); lat_ = len(re.findall('[a-z]', text.lower()))
        lang = 'none' if not text else ('ru' if cyr >= lat_ else 'en')
        row = dict(text=text, keywords=';'.join(dict.fromkeys(kws)), keyword_s=kw_s,
                   addressed='yes' if text else 'no', lang=lang, age_group='',
                   eos_s=round(acc[0].get('first_eos', acc[0]['eos']), 3) if acc else '', text_s=round(acc[-1]['text_ready'], 3) if acc else '')
        stats = dict(audio_s=T / SR, fe_s=t_fe, vad_s=t_vad, asr_s=t_asr, lat_ms=lat / SR * 1000)
        res = dict(row=row, segs=segs, stats=stats)
        if keep_audio:
            res['audio'] = out[:T]
        return res
