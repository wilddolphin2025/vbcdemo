"""Module 1 intelligibility: Whisper large-v3 (MLX, local) on tts_out/*.wav with the language set -> tts_asr.csv"""
import os, csv, sys, mlx_whisper
folder = sys.argv[1] if len(sys.argv) > 1 else 'tts_out'; out = sys.argv[2] if len(sys.argv) > 2 else 'tts_asr.csv'
rows = []
for f in sorted(os.listdir(folder)):
    if not f.endswith('.wav'):
        continue
    lang = 'ru' if f.startswith('r') else 'en'
    r = mlx_whisper.transcribe(os.path.join(folder, f), path_or_hf_repo='mlx-community/whisper-large-v3-mlx', language=lang, temperature=0.0)
    rows.append(dict(id=f[:-4], text=r['text'].strip()))
w = csv.DictWriter(open(out, 'w', newline='', encoding='utf-8'), ['id', 'text']); w.writeheader(); w.writerows(rows)
print(len(rows), 'rows ->', out)
