"""Part B: run the Chatty pipeline over a live 6-channel session and write my_session_N.csv (people only).

    python solution/run_live.py live/session_1/mic6.flac my_session_1.csv

The ch5 -> mic delay of the live robot differs from robot_dev (the playback path changes between boots), so it is
estimated blindly from the audio (cross-correlation ch5 vs ch1 on the first 60 s where ch5 is active) and the
reference / mics are re-aligned before the calibrated AEC. No labels are used."""
import sys, os, csv, json, time, resource, numpy as np, soundfile as sf
from scipy.signal import correlate
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import Pipeline, DEFAULT_FE

DEV_LAG = -180          # mic minus ch5 lag on robot_dev (delay_v*.npy); DEFAULT_FE uses mic_delay=224 for it


def estimate_lag(x, sr=16000, max_s=60.0):
    act = np.convolve(np.abs(x[:, 5]) > 1e-3, np.ones(sr // 2) / (sr // 2), 'same') > 0.5
    lags = []; used = 0.0; i = 0
    while i + sr * 2 <= len(x) and used < max_s:
        if act[i:i + 2 * sr].mean() > 0.9:
            s5 = x[i:i + 2 * sr, 5]; m = x[i:i + 2 * sr, 1]
            cc = correlate(m, s5, 'full', method='fft'); lag = int(np.argmax(np.abs(cc)) - (len(s5) - 1))
            if abs(lag) < 2000:
                lags.append(lag)
            used += 2.0
        i += 2 * sr
    return int(np.median(lags)) if lags else DEV_LAG, len(lags)


def main():
    src, out = sys.argv[1], sys.argv[2]
    cfg = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    x, sr = sf.read(src, dtype='float64'); assert sr == 16000 and x.shape[1] == 6
    lag, n = estimate_lag(x)
    d = (224 + DEV_LAG) - lag + 0           # = 44 - lag: wanted (mic delay - ref delay)
    fe = dict(DEFAULT_FE); fe.update(mic_delay=max(0, d), ref_delay=max(0, -d))
    cfg.setdefault('turn_gap', 0.6)
    pl = Pipeline(fe_kwargs=fe, **cfg)
    t0 = time.perf_counter(); r = pl.run(x); wall = time.perf_counter() - t0
    rows = []
    for s in r['segs']:
        if not s['ok']:
            continue
        rows.append(dict(start_s=round(s.get('span_start', s['start']), 2), end_s=round(s['last_speech'], 2), text=s['text']))
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, ['start_s', 'end_s', 'text']); w.writeheader(); w.writerows(rows)
    st = r['stats']; st.update(lag_mic_minus_ch5=lag, lag_windows=n, mic_delay=fe['mic_delay'], ref_delay=fe['ref_delay'], wall_s=wall,
                               segments=len(r['segs']), accepted=len(rows), peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
    json.dump(st, open(out.replace('.csv', '_stats.json'), 'w'), indent=1)
    print(out, json.dumps(st))


if __name__ == '__main__':
    main()
