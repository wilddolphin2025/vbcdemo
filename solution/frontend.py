"""Streaming multichannel front-end for Chatty: delay alignment -> per-mic subband AEC (ch5 reference)
-> 4-mic fixed beam (average) -> residual-echo suppression -> stationary noise suppression.

Everything is causal and block-based (hop = 128 samples = 8 ms). Algorithmic latency =
analysis window (512 samples = 32 ms) + mic delay used to make the echo path causal (D samples).
"""
import numpy as np

SR = 16000


class FrontEnd:
    def __init__(self, n_fft=512, hop=128, taps=10, mic_delay=224, mu=0.25, res_over=2.0, res_floor_db=-35.0,
                 ns=True, ns_floor_db=-15.0, res=True, leak_init=0.3, mics=(1, 2, 3, 4), calib=None, leak_scale=1.0, beam=None, ref_delay=0):
        self.N, self.H, self.L, self.D = n_fft, hop, taps, mic_delay
        self.mics = list(mics); K = n_fft // 2 + 1
        self.beamW = None
        if beam is not None:
            self.beamW = np.conj(np.load(beam)['W'])   # (K, 4): output = sum_m conj(w_m) * X_m
        M = 1 if self.beamW is not None else len(self.mics)
        self.win = np.sqrt(np.hanning(n_fft + 1)[:-1]).astype(np.float64)  # sqrt-Hann analysis & synthesis, 75% overlap
        self.wsum = np.sum(self.win ** 2) / hop
        self.W = np.zeros((M, K, taps), np.complex128)
        self.X = np.zeros((K, taps), np.complex128)          # reference history (newest first)
        self.mu, self.res_over, self.res, self.ns = mu, res_over, res, ns
        self.res_floor = 10 ** (res_floor_db / 20); self.ns_floor = 10 ** (ns_floor_db / 20)
        self.Sxx = np.full(K, 1e-6)                             # smoothed ref power
        self.leak = np.full(K, leak_init)                       # residual/echo-estimate power ratio
        if calib is not None:
            c = np.load(calib) if isinstance(calib, str) else calib
            self.W = c['W'].copy(); self.leak = np.asarray(c['leak']) * leak_scale
        self.Rprev = np.zeros(K)
        self.noise = np.full(K, 1e-7); self.Pe = np.full(K, 1e-7)
        self.Gprev = np.ones(K)
        self.inbuf_mic = np.zeros((len(self.mics), n_fft)); self.inbuf_ref = np.zeros(n_fft)
        self.delay_line = np.zeros((len(self.mics), mic_delay))
        self.ref_line = np.zeros(ref_delay); self.Dr = ref_delay
        self.ola = np.zeros(n_fft)
        self.frames = 0
        # diagnostics per frame
        self.echo_power = []; self.out_power = []

    def process(self, block):
        """block: (hop, 6) float array in board channel order. Returns (hop,) enhanced mono signal."""
        H, N = self.H, self.N
        mic = block[:, self.mics].T                              # (4, H)
        ref = block[:, 5]
        if self.Dr:
            rl = np.concatenate([self.ref_line, ref]); ref, self.ref_line = rl[:H], rl[H:]
        # delay mics by D samples so that the echo path ch5 -> mic becomes causal (ref lags mics by ~180 samples)
        dl = np.concatenate([self.delay_line, mic], axis=1)
        mic_d, self.delay_line = dl[:, :H], dl[:, H:]
        self.inbuf_mic = np.concatenate([self.inbuf_mic[:, H:], mic_d], axis=1)
        self.inbuf_ref = np.concatenate([self.inbuf_ref[H:], ref])
        Dm = np.fft.rfft(self.inbuf_mic * self.win, axis=1)     # (4, K)
        if self.beamW is not None:
            Dm = np.sum(self.beamW.T * Dm, axis=0, keepdims=True)  # (1, K) fixed echo-nulling beam
        Xr = np.fft.rfft(self.inbuf_ref * self.win)              # (K,)
        self.X = np.concatenate([Xr[:, None], self.X[:, :-1]], axis=1)
        xp = np.abs(Xr) ** 2
        self.Sxx = 0.9 * self.Sxx + 0.1 * np.sum(np.abs(self.X) ** 2, axis=1) / self.L
        Y = np.einsum('mkl,kl->mk', np.conj(self.W), self.X)    # echo estimate per mic
        E = Dm - Y
        ref_active = self.Sxx.sum() > 1e-5
        if ref_active:
            # NLMS with a simple double-talk guard: step scaled by echo-estimate / error power ratio
            pe = np.mean(np.abs(E) ** 2, axis=0); py = np.mean(np.abs(Y) ** 2, axis=0)
            pd = np.mean(np.abs(Dm) ** 2, axis=0)
            step = self.mu * np.clip((py + 1e-3 * pd) / (pe + 1e-12), 0.05, 1.0)
            norm = np.maximum(self.L * self.Sxx, np.sum(np.abs(self.X) ** 2, axis=1)) + 1e-6 * self.N
            self.W += (step / norm)[None, :, None] * self.X[None, :, :] * np.conj(E)[:, :, None]
        Eb = E.mean(axis=0); Yb = Y.mean(axis=0)                 # fixed beam: average of the 4 cancelled mics
        pe_b = np.abs(Eb) ** 2; py_b = np.abs(Yb) ** 2
        G = np.ones_like(pe_b)
        if self.res:
            R = self.leak * py_b
            R = np.maximum(R, 0.6 * self.Rprev)                  # reverberant tail of the residual echo
            self.Rprev = R
            G = np.maximum(1 - self.res_over * R / (pe_b + 1e-12), self.res_floor ** 2)
            G = np.sqrt(G)
        if self.ns:
            # minimum-statistics-like noise tracker + Wiener gain (decision-directed)
            self.Pe = 0.8 * self.Pe + 0.2 * pe_b
            self.noise = np.where(self.Pe < self.noise, 0.9 * self.noise + 0.1 * self.Pe, self.noise * 1.002)
            snr_post = pe_b / (self.noise + 1e-12)
            snr_prio = 0.98 * (self.Gprev ** 2) * snr_post + 0.02 * np.maximum(snr_post - 1, 0)
            Gn = np.maximum(snr_prio / (1 + snr_prio), self.ns_floor)
            G = G * Gn
        self.Gprev = G
        self.last_diag = (float(pe_b.sum()), float(R.sum()) if self.res else 0.0, float((G ** 2 * pe_b).sum()), float(self.Sxx.sum()))
        S = G * Eb
        out = np.fft.irfft(S, n=N) * self.win / self.wsum
        self.ola += out
        y = self.ola[:H].copy()
        self.ola = np.concatenate([self.ola[H:], np.zeros(H)])
        self.frames += 1
        return y

    def latency_samples(self):
        return self.N + self.D - self.H  # samples between a sound reaching the mic and the start of its output hop... approx


def run_file(x, **kw):
    """Run the streaming front-end over a whole (T, 6) array; returns mono output aligned to input time
    (the algorithmic delay is removed by shifting so that downstream timestamps stay in file time)."""
    fe = FrontEnd(**kw)
    H = fe.H
    T = len(x); pad = (-T) % H
    xx = np.concatenate([x, np.zeros((pad, x.shape[1]))]) if pad else x
    out = np.concatenate([fe.process(xx[i:i + H]) for i in range(0, len(xx), H)])
    lat = fe.N - fe.H + fe.D
    y = np.concatenate([out[lat:], np.zeros(lat)])[:T]
    return y, lat
