"""Part B channel analysis of live/session_N/mic6.flac: levels, ch5->mic delay, ch0 vs raw, robot vs human level."""
import sys, csv, json, numpy as np, soundfile as sf
from scipy.signal import correlate
def db(x): return 10 * np.log10(np.mean(x ** 2) + 1e-15)
out = {}
for n in (1, 2):
    x, sr = sf.read(f'live/session_{n}/mic6.flac', dtype='float64')
    ref = list(csv.DictReader(open(f'live/session_{n}/reference.csv', encoding='utf-8')))
    o = dict(duration_s=round(len(x) / sr, 1), channels=x.shape[1])
    o['rms_dbfs_whole'] = [round(db(x[:, c]), 1) for c in range(6)]
    o['peak'] = [round(float(np.max(np.abs(x[:, c]))), 3) for c in range(6)]
    o['ch5_active_pct'] = round(100 * float(np.mean(np.convolve(np.abs(x[:, 5]) > 1e-4, np.ones(800) / 800, 'same') > 0.05)), 1)
    def seglev(who, over=None):
        lv = {c: [] for c in range(6)}
        for r in ref:
            if r['who'] != who or (over is not None and r['over_robot_speech'] != over):
                continue
            a, b = int(float(r['start_s']) * sr), int(float(r['end_s']) * sr)
            if b - a < sr * 0.3: continue
            for c in range(6): lv[c].append(db(x[a:b, c]))
        return {c: round(float(np.median(v)), 1) if v else None for c, v in lv.items()}, len(lv[0])
    o['robot_segments_median_dbfs'], o['n_robot'] = seglev('robot')
    o['human_segments_median_dbfs'], o['n_human'] = seglev('human')
    o['human_over_robot_median_dbfs'], o['n_human_over'] = seglev('human', 'yes')
    # quiet floor: 10th percentile of 1-s frame levels on ch1
    fr = [db(x[i:i + sr, 1]) for i in range(0, len(x) - sr, sr)]
    o['floor_ch1_p10_dbfs'] = round(float(np.percentile(fr, 10)), 1)
    fr0 = [db(x[i:i + sr, 0]) for i in range(0, len(x) - sr, sr)]
    o['floor_ch0_p10_dbfs'] = round(float(np.percentile(fr0, 10)), 1)
    # delays: ch5 -> ch1..4 and ch1 -> ch0, from cross-correlation on robot speech segments (median over segments)
    dl = {c: [] for c in range(0, 5)}
    for r in ref:
        if r['who'] != 'robot': continue
        a, b = int(float(r['start_s']) * sr), int(float(r['end_s']) * sr)
        if b - a < sr: continue
        s5 = x[a:b, 5]
        if np.std(s5) < 1e-3: continue
        for c in range(1, 5):
            cc = correlate(x[a:b, c], s5, 'full', method='fft'); lag = np.argmax(np.abs(cc)) - (len(s5) - 1)
            if abs(lag) < 3000: dl[c].append(int(lag))
        cc = correlate(x[a:b, 0], x[a:b, 1], 'full', method='fft'); lag = np.argmax(np.abs(cc)) - (b - a - 1)
        if abs(lag) < 3000: dl[0].append(int(lag))
    o['lag_mic_minus_ch5_samples_median'] = {f'ch{c}': (int(np.median(dl[c])) if dl[c] else None) for c in range(1, 5)}
    o['lag_ch0_minus_ch1_samples_median'] = int(np.median(dl[0])) if dl[0] else None
    o['lag_n_segments'] = len(dl[1])
    out[f'session_{n}'] = o
json.dump(out, open('work/channel_analysis.json', 'w'), indent=1)
print(json.dumps(out, indent=0))
