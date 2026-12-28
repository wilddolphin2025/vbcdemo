"""Run the pipeline over a data split and write predictions_<variant>.csv (one row per mic/*.wav)."""
import sys, os, csv, glob, json, time, argparse, numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import Pipeline
ap = argparse.ArgumentParser()
ap.add_argument('split'); ap.add_argument('out'); ap.add_argument('--cfg', default='{}'); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--ids', default=''); ap.add_argument('--shard', default='0/1'); ap.add_argument('--stats', default='')
a = ap.parse_args()
cfg = json.loads(a.cfg)
pl = Pipeline(**cfg)
files = sorted(glob.glob(os.path.join(a.split, 'mic', '*.wav')))
if a.ids:
    keep = set(open(a.ids).read().split()); files = [f for f in files if os.path.basename(f)[:-4] in keep]
k, n = map(int, a.shard.split('/')); files = files[k::n]
if a.limit: files = files[:a.limit]
cols = ['id', 'text', 'keywords', 'keyword_s', 'addressed', 'lang', 'age_group', 'eos_s', 'text_s']
st = []
with open(a.out, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, cols); w.writeheader()
    for p in files:
        x, sr = sf.read(p, dtype='float64'); assert sr == 16000
        r = pl.run(x)
        row = dict(id=os.path.basename(p)[:-4], **r['row']); w.writerow(row)
        st.append(dict(id=row['id'], **r['stats'], segs=[dict(start=s['start'], end=s['last_speech'], eos=s['eos'], ready=s['text_ready'], echo_db=s['echo_db'], ok=s['ok'], text=s['text']) for s in r['segs']]))
if a.stats:
    json.dump(st, open(a.stats, 'w'), ensure_ascii=False)
