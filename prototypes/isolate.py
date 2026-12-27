"""Pull one note out of a mix, given a list of notes. Written from the published idea (score-informed
NMF, Ewert & Mueller, ICASSP 2012): every note may only use the frequencies near its own partials while
it sounds; what the notes can't explain is shared out."""
import numpy as np

def stft(x, n, hop):
    pad = n // 2
    x = np.pad(x, (pad, pad + hop + n))
    count = 1 + (len(x) - n) // hop
    w = np.hanning(n + 1)[:-1].astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop][:count] * w
    return np.fft.rfft(frames, axis=1).T.astype(np.complex64)

def istft(X, n, hop, length):
    w = np.hanning(n + 1)[:-1].astype(np.float32)
    frames = np.fft.irfft(X.T, n, axis=1).astype(np.float32) * w
    out = np.zeros(n + hop * (len(frames) - 1) + n, np.float32); norm = np.zeros_like(out)
    for i, f in enumerate(frames):
        out[i * hop:i * hop + n] += f; norm[i * hop:i * hop + n] += w * w
    out /= np.maximum(norm, 1e-3)
    return out[n // 2:n // 2 + length]

def isolate(mix, sr, notes, target, context=0.3, n=4096, hop=1024, harmonics=40, iterations=40, release=0.35,
            segment=0.25, attack=True, share_rest=True, detune=None, oracle=None, upto=None):
    """notes: (start_s, end_s, midi); target: index of the note to keep. Returns the note alone over
    [start - context, end + release + context], and where that begins (in samples)."""
    a = max(0, int((notes[target][0] - context) * sr)); b = min(len(mix), int((max(notes[target][1], upto or 0) + release + context) * sr))
    x = mix[a:b]; X = stft(x, n, hop); V = np.abs(X) + 1e-7; F, T = V.shape
    if oracle is not None:
        S = np.abs(stft(oracle[a:b], n, hop)); N = np.abs(stft(x - oracle[a:b], n, hop))
        return istft(X * (S / (S + N + 1e-7)), n, hop, len(x)), a
    times = a / sr + np.arange(T) * hop / sr; bins = np.arange(F) * sr / n
    W, H, owner = [], [], []
    for j, (s, e, m) in enumerate(notes):
        if e + release < times[0] or s > times[-1]: continue
        f0 = 440 * 2 ** ((m - 69) / 12) * 2 ** ((detune[j] if detune is not None and detune[j] is not None else 0) / 1200)
        w = np.zeros(F, np.float32)
        for h in range(1, harmonics + 1):
            f = h * f0
            if f > min(12000, sr / 2 - 200): break
            width = max(2.0 * sr / n, f * (2 ** (25 / 1200) - 1))
            near = np.abs(bins - f) < width
            w[near] = np.maximum(w[near], (1 - np.abs(bins[near] - f) / width * 0.7) / h)
        lo, hi = s - n / sr / 2, e + release
        parts = max(1, int(round((min(hi, times[-1]) - max(lo, times[0])) / segment)))
        centers = np.linspace(max(lo, times[0]), min(hi, times[-1]), parts + 1)
        for c in centers if parts > 1 else [None]:
            g = ((times >= lo) & (times <= hi)).astype(np.float32)
            if c is not None: g = g * np.clip(1 - np.abs(times - c) / (centers[1] - centers[0] + 1e-9), 0, 1)
            if g.sum() == 0: continue
            W.append(w.copy()); H.append(g * V.mean()); owner.append(j)
        if attack:
            g = np.exp(-0.5 * ((times - s - 0.01) / (n / sr / 4)) ** 2).astype(np.float32); g[g < 0.05] = 0
            if g.sum() > 0:
                W.append(np.full(F, 0.02, np.float32) / (1 + bins / 3000)); H.append(g * V.mean()); owner.append(j + 10000)
    W.append(np.full(F, 0.02, np.float32) / (1 + bins / 3000)); H.append(np.full(T, V.mean(), np.float32)); owner.append(-1)
    W, H, owner = np.array(W, np.float32).T, np.array(H, np.float32), np.array(owner)
    for _ in range(iterations):
        R = V / (W @ H + 1e-7); W *= (R @ H.T) / (H.sum(1)[None, :] + 1e-7)
        scale = W.sum(0) + 1e-9; W /= scale; H *= scale[:, None]
        R = V / (W @ H + 1e-7); H *= (W.T @ R) / (W.sum(0)[:, None] + 1e-7)
    total = W @ H + 1e-7
    mine = W[:, owner == target] @ H[owner == target]
    est = mine.copy()
    if attack:
        est += W[:, owner == target + 10000] @ H[owner == target + 10000]
    if share_rest:
        tonal = W[:, (owner >= 0) & (owner < 10000)] @ H[(owner >= 0) & (owner < 10000)]
        est += (W[:, owner == -1] @ H[owner == -1]) * (mine.sum(0) / (tonal.sum(0) + 1e-7))[None, :]
    return istft(X * np.clip(est / total, 0, 1), n, hop, len(x)), a
