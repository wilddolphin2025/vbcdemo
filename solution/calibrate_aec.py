"""Calibrate the AEC on robot_dev (real Chatty 09 echo, no people): converge the subband echo filters on the
three volume recordings and store them as the warm start, plus the residual-echo leak spectrum."""
import sys, os, numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frontend import FrontEnd
out = sys.argv[1] if len(sys.argv) > 1 else 'models/aec_calib.npz'
beam = sys.argv[2] if len(sys.argv) > 2 else None
fe = FrontEnd(res=False, ns=False, beam=beam)
H = fe.H
num = np.zeros(fe.N // 2 + 1); den = np.zeros(fe.N // 2 + 1)
for passno in range(2):
    for v in (80, 60, 100, 80):
        x, sr = sf.read('robot_dev/rec_v%d.wav' % v, dtype='float64')
        x = x[: (len(x) // H) * H]
        for i in range(0, len(x), H):
            blk = x[i:i + H]
            fe.process(blk)
            if passno == 1 and fe.Sxx.sum() > 1e-4:
                # accumulate residual vs echo-estimate power on the beam
                Y = np.einsum('mkl,kl->mk', np.conj(fe.W), fe.X).mean(0)
                Dm = np.fft.rfft(fe.inbuf_mic * fe.win, axis=1)
                if fe.beamW is not None: Dm = np.sum(fe.beamW.T * Dm, axis=0, keepdims=True)
                E = (Dm - np.einsum('mkl,kl->mk', np.conj(fe.W), fe.X)).mean(0)
                num += np.abs(E) ** 2; den += np.abs(Y) ** 2
leak = num / (den + 1e-12)
np.savez(out, W=fe.W, leak=leak)
print('saved', out, 'leak dB (median, 10/90 pct):', np.round(10 * np.log10(np.percentile(leak, [50, 10, 90])), 1))
