"""Fixed echo-nulling beamformer: per frequency bin, w = principal generalized eigenvector of
(R_speech, R_echo), where R_echo is the 4x4 spatial covariance of the robot's own voice measured on robot_dev
(real Chatty 09 recordings) and R_speech is the average covariance of people's speech on data/dev (quiet items).
Echo from the speaker inside the head is a fixed near-field source, so the same null also removes the
non-linear part of the echo that a linear AEC cannot model."""
import sys, csv, numpy as np, soundfile as sf, scipy.linalg as sla
from scipy.signal import stft
N, H = 512, 128

def cov(sig4, mask=None):
    _, _, Z = stft(sig4.T, nperseg=N, noverlap=N - H)   # (4, K, T)
    if mask is not None:
        m = np.zeros(Z.shape[2], bool); mm = mask[:Z.shape[2]]; m[:len(mm)] = mm
        Z = Z[:, :, m]
    return np.einsum('mkt,nkt->kmn', Z, np.conj(Z)) / max(1, Z.shape[2]), Z.shape[2]

def frame_mask(x, start, end, sr=16000):
    T = len(x) // H + 2; t = np.arange(T) * H / sr
    return (t >= start) & (t <= end)

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'models/beam_gev.npz'
    K = N // 2 + 1
    Re = np.zeros((K, 4, 4), complex); ne = 0
    for v in (60, 80, 100):
        x, _ = sf.read('robot_dev/rec_v%d.wav' % v)
        ref = x[:, 5]
        # frames where the speaker plays (ref energy) -> echo covariance
        e = np.convolve(ref ** 2, np.ones(N) / N, 'same')[::H]
        m = e > 1e-5
        C, n = cov(x[:, 1:5], m); Re += C * n; ne += n
    Re /= ne
    Rs = np.zeros((K, 4, 4), complex); ns = 0
    for r in csv.DictReader(open('data/dev/labels.csv')):
        if r['condition'] != 'quiet' or r['kind'] != 'sentence':
            continue
        x, _ = sf.read('data/dev/mic/%s.wav' % r['id'])
        m = frame_mask(x, float(r['speech_start_s']), float(r['speech_end_s']))
        C, n = cov(x[:, 1:5], m)
        p = np.real(np.trace(C, axis1=1, axis2=2)).sum() + 1e-12
        Rs += C / p; ns += 1
    Rs /= ns
    W = np.zeros((K, 4), complex)
    for k in range(K):
        A = Re[k] + 1e-3 * np.real(np.trace(Re[k])) / 4 * np.eye(4)      # diagonal loading
        vals, vecs = sla.eigh(Rs[k], A)
        w = vecs[:, -1]
        # scale: speech response equal to the 4-mic average (power)
        g = np.sqrt(np.real(np.ones(4) @ Rs[k] @ np.ones(4)) / 16 / (np.real(np.conj(w) @ Rs[k] @ w) + 1e-20))
        # phase: align with mic average
        ph = np.angle(np.conj(w) @ Rs[k] @ np.ones(4))
        W[k] = w * g * np.exp(1j * ph)
    echo_red = [10 * np.log10(np.real(np.ones(4) @ Re[k] @ np.ones(4)) / 16 / np.real(np.conj(W[k]) @ Re[k] @ W[k])) for k in range(K)]
    np.savez(out, W=W, Re=Re, Rs=Rs)
    print('saved', out, 'echo reduction vs mic-average at equal speech power, dB: median %.1f, by band:' % np.median(echo_red),
          [round(float(np.mean(echo_red[a:b])), 1) for a, b in ((1, 16), (16, 64), (64, 128), (128, 257))])
