"""Local offline ASR back-ends (sherpa-onnx). All models run on CPU, int8 encoders."""
import os, sherpa_onnx
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(os.path.dirname(HERE), 'models')

CONFIGS = {
    'giga4': dict(dir='sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28', enc='encoder.int8.onnx', dec='decoder.onnx', joi='joiner.onnx'),
    'giga3': dict(dir='sherpa-onnx-nemo-transducer-punct-giga-am-v3-russian-2025-12-16', enc='encoder.int8.onnx', dec='decoder.onnx', joi='joiner.onnx'),
    'parakeet3': dict(dir='parakeet-v3-int8', enc='encoder.int8.onnx', dec='decoder.int8.onnx', joi='joiner.int8.onnx'),
    'parakeet2en': dict(dir='sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8', enc='encoder.int8.onnx', dec='decoder.int8.onnx', joi='joiner.int8.onnx'),
    'parakeet110en': dict(dir='sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8', enc='encoder.int8.onnx', dec='decoder.int8.onnx', joi='joiner.int8.onnx'),
}

def make_recognizer(name='giga4', threads=2, method='greedy_search', hotwords_file='', hotwords_score=1.5):
    c = CONFIGS[name]; d = os.path.join(MODELS, c['dir'])
    kw = dict(encoder=os.path.join(d, c['enc']), decoder=os.path.join(d, c['dec']), joiner=os.path.join(d, c['joi']),
              tokens=os.path.join(d, 'tokens.txt'), num_threads=threads, model_type='nemo_transducer',
              decoding_method=method, sample_rate=16000, feature_dim=64 if name.startswith('giga') else 128)
    if hotwords_file:
        kw.update(hotwords_file=hotwords_file, hotwords_score=hotwords_score, decoding_method='modified_beam_search', max_active_paths=4)
    return sherpa_onnx.OfflineRecognizer.from_transducer(**kw)

def transcribe(rec, audio, sr=16000):
    s = rec.create_stream(); s.accept_waveform(sr, audio); rec.decode_stream(s)
    return s.result
