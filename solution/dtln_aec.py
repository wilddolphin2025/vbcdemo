"""Streaming DTLN-aec (Westhausen & Meyer 2021, MIT licence, pretrained on the Microsoft AEC-Challenge data).
Block 512 / shift 128 (32 ms window, 8 ms hop). Run with TFLite (ai-edge-litert) on CPU, 1 thread."""
import os, numpy as np
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # pragma: no cover
    from tflite_runtime.interpreter import Interpreter
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(os.path.dirname(HERE), 'models', 'DTLN-aec', 'pretrained_models')


class DTLNAEC:
    def __init__(self, size=128, threads=1):
        p = os.path.join(MODELS, 'dtln_aec_%d' % size)
        self.i1 = Interpreter(model_path=p + '_1.tflite', num_threads=threads); self.i1.allocate_tensors()
        self.i2 = Interpreter(model_path=p + '_2.tflite', num_threads=threads); self.i2.allocate_tensors()
        self.d1i, self.d1o = self.i1.get_input_details(), self.i1.get_output_details()
        self.d2i, self.d2o = self.i2.get_input_details(), self.i2.get_output_details()
        self.s1 = np.zeros(self.d1i[1]['shape'], np.float32); self.s2 = np.zeros(self.d2i[1]['shape'], np.float32)
        self.bm = np.zeros(512, np.float32); self.bl = np.zeros(512, np.float32); self.ob = np.zeros(512, np.float32)

    def process(self, mic, lpb):
        """mic, lpb: 128 new samples each -> 128 output samples (delayed by 384 samples = 24 ms)."""
        self.bm[:-128] = self.bm[128:]; self.bm[-128:] = mic
        self.bl[:-128] = self.bl[128:]; self.bl[-128:] = lpb
        F = np.fft.rfft(self.bm).astype(np.complex64)
        mag = np.abs(F).reshape(1, 1, -1).astype(np.float32)
        lmag = np.abs(np.fft.rfft(self.bl)).reshape(1, 1, -1).astype(np.float32)
        i1 = self.i1
        i1.set_tensor(self.d1i[0]['index'], mag); i1.set_tensor(self.d1i[2]['index'], lmag)
        i1.set_tensor(self.d1i[1]['index'], self.s1); i1.invoke()
        mask = i1.get_tensor(self.d1o[0]['index']); self.s1 = i1.get_tensor(self.d1o[1]['index'])
        est = np.fft.irfft(F * mask).reshape(1, 1, -1).astype(np.float32)
        i2 = self.i2
        i2.set_tensor(self.d2i[1]['index'], self.s2); i2.set_tensor(self.d2i[0]['index'], est)
        i2.set_tensor(self.d2i[2]['index'], self.bl.reshape(1, 1, -1)); i2.invoke()
        ob = i2.get_tensor(self.d2o[0]['index']); self.s2 = i2.get_tensor(self.d2o[1]['index'])
        self.ob[:-128] = self.ob[128:]; self.ob[-128:] = 0; self.ob += np.squeeze(ob)
        return self.ob[:128].copy()


def run_dtln(mic, lpb, size=128):
    d = DTLNAEC(size)
    T = len(mic); pad = (-T) % 128
    mic = np.concatenate([mic, np.zeros(pad)]); lpb = np.concatenate([lpb, np.zeros(pad)])
    out = np.concatenate([d.process(mic[i:i + 128], lpb[i:i + 128]) for i in range(0, len(mic), 128)])
    lat = 384
    return np.concatenate([out[lat:], np.zeros(lat)])[:T]
