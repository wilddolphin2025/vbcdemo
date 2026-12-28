"""Module 1: local offline RU+EN TTS - Piper VITS voices (ONNX) run with onnxruntime on CPU (2 threads),
espeak-ng IPA phonemisation (same front-end Piper uses). Streams audio clause by clause; measures
text -> first audio, RTF and peak RSS.

    python solution/tts.py tts tts_out            (all 50 sentences + tts_out/tts_timing.json)
    python solution/tts.py --say ru "Привет! Я Chatty."   (demo, writes say.wav)
"""
import os, re, sys, csv, time, json, argparse, resource, subprocess, numpy as np, soundfile as sf, onnxruntime as ort
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from tts_text import normalize
MODELS = os.path.join(os.path.dirname(HERE), 'models')
VOICES = {'ru': 'vits-piper-ru_RU-denis-medium', 'en': 'vits-piper-en_US-kristin-medium'}
ESPEAK = {'ru': 'ru', 'en': 'en-us'}


class PiperVoice:
    def __init__(self, lang, threads=2, voice=None):
        d = os.path.join(MODELS, voice or VOICES[lang]); onnx = [f for f in os.listdir(d) if f.endswith('.onnx')][0]
        self.cfg = json.load(open(os.path.join(d, onnx + '.json'), encoding='utf-8'))
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(os.path.join(d, onnx), so, providers=['CPUExecutionProvider'])
        self.map = self.cfg['phoneme_id_map']; self.sr = self.cfg['audio']['sample_rate']; self.lang = lang
        inf = self.cfg['inference']; self.scales = np.array([inf['noise_scale'], inf.get('length_scale', 1) * 1.05, inf['noise_w']], np.float32)

    def phonemes(self, clause):
        out = subprocess.run(['espeak-ng', '-q', '--ipa', '-v', ESPEAK[self.lang], clause], capture_output=True, text=True).stdout
        return ' '.join(out.replace('\u200d', '').split())

    def ids(self, ph, punct):
        ids = [self.map['^'][0], self.map['_'][0]]
        for ch in ph + punct:
            if ch in self.map:
                ids += [self.map[ch][0], self.map['_'][0]]
        return ids + [self.map['$'][0]]

    def stream(self, text):
        """yields float32 audio per clause (split at , . ! ? ; : and dashes)."""
        for m in re.finditer(r'([^,.!?;:—…]+)([,.!?;:—…]*)', text):
            body, p = m.group(1).strip(' «»"\''), m.group(2)
            if not body.strip():
                continue
            ph = self.phonemes(body)
            punct = (p.replace('—', ',').replace('…', '.') or ',')[:1] + ' '
            x = np.array([self.ids(ph, punct)], np.int64)
            a = self.sess.run(None, {'input': x, 'input_lengths': np.array([x.shape[1]], np.int64), 'scales': self.scales})[0]
            yield a.reshape(-1).astype(np.float32)


def synth(voice, text, lang):
    t0 = time.perf_counter(); first = None; parts = []
    for a in voice.stream(normalize(text, lang)):
        if first is None:
            first = time.perf_counter() - t0
        parts.append(a); parts.append(np.zeros(int(0.06 * voice.sr), np.float32))
    total = time.perf_counter() - t0
    audio = np.concatenate(parts) if parts else np.zeros(1, np.float32)
    audio = 0.9 * audio / (np.max(np.abs(audio)) + 1e-9)
    return audio, voice.sr, first if first is not None else total, total


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('folder', nargs='?', default='tts'); ap.add_argument('out', nargs='?', default='tts_out')
    ap.add_argument('--threads', type=int, default=2); ap.add_argument('--say', nargs=2)
    a = ap.parse_args()
    if a.say:
        v = PiperVoice(a.say[0], a.threads); audio, sr, f, t = synth(v, a.say[1], a.say[0])
        sf.write('say.wav', audio, sr); print('say.wav: first audio %.3f s, total %.3f s, %.2f s of audio' % (f, t, len(audio) / sr)); return
    os.makedirs(a.out, exist_ok=True)
    voices = {l: PiperVoice(l, a.threads) for l in ('ru', 'en')}
    for l in voices:  # warm-up
        synth(voices[l], 'Привет.' if l == 'ru' else 'Hello.', l)
    rows = []
    for lang, fn in (('ru', 'sentences_ru.tsv'), ('en', 'sentences_en.tsv')):
        for r in csv.DictReader(open(os.path.join(a.folder, fn), encoding='utf-8'), delimiter='\t'):
            audio, sr, first, total = synth(voices[lang], r['text'], lang)
            sf.write(os.path.join(a.out, r['id'] + '.wav'), audio, sr)
            rows.append(dict(id=r['id'], lang=lang, first_audio_s=round(first, 4), synth_s=round(total, 4), audio_s=round(len(audio) / sr, 3),
                             rtf=round(total / (len(audio) / sr), 4), normalized=normalize(r['text'], lang)))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)   # macOS reports bytes
    f = np.array([r['first_audio_s'] for r in rows]); rt = np.array([r['rtf'] for r in rows])
    summ = dict(n=len(rows), first_audio_p50=round(float(np.percentile(f, 50)), 4), first_audio_p90=round(float(np.percentile(f, 90)), 4),
                rtf_mean=round(float(rt.mean()), 4), rtf_p90=round(float(np.percentile(rt, 90)), 4),
                rtf_total=round(float(sum(r['synth_s'] for r in rows) / sum(r['audio_s'] for r in rows)), 4), threads=a.threads, peak_rss_mb=round(rss, 1))
    json.dump(dict(summary=summ, rows=rows), open(os.path.join(a.out, 'tts_timing.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
