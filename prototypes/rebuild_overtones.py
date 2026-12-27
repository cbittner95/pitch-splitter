"""Rebuild a cleaned slice overtone by overtone. While no other detected note shares an overtone, it is copied from the
original recording; only shared moments are bridged. Uses the mix, the cleaned slice and the detected notes, never the true ones."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

def tracks(x, sr, fs, win, hop):
    w = np.hanning(win + 2)[1:-1]; p = win // 2; n = len(x); y = np.pad(x.astype(np.float64), (p, p + win)); at = np.arange(0, n + hop, hop)
    fr = np.lib.stride_tricks.sliding_window_view(y, win)[at] * w; k = np.arange(win)
    X = fr @ np.exp(-2j * np.pi * np.outer(k, fs) / sr); X *= np.exp(-2j * np.pi * np.outer(at - p, fs) / sr)
    inside = np.pad(np.ones(n), (p, p + win)); cover = np.lib.stride_tricks.sliding_window_view(inside, win)[at] @ w
    return (2 * X / np.maximum(cover, .35 * w.sum())[:, None]).T, at / sr

def render(Z, tg, fs, n, sr):
    t = np.arange(n) / sr; y = np.zeros(n)
    for z, f in zip(Z, fs): y += ((np.interp(t, tg, z.real) + 1j * np.interp(t, tg, z.imag)) * np.exp(2j * np.pi * f * t)).real
    return y

def overtones(x, mix, sr, f0, count):
    """Where the overtones really are: strings are stiff, so they lie a little above whole multiples."""
    n = 1 << 17; S = np.abs(np.fft.rfft(x * np.hanning(len(x) * 2)[len(x):], n)); hs, r, wt = [], [], []
    for h in range(1, count + 1):
        lo, hi = int(h * f0 * 2 ** (-20 / 1200) * n / sr), int(np.ceil(h * f0 * 2 ** ((20 + 1.5 * h) / 1200) * n / sr)); k = lo + S[lo:hi + 1].argmax()
        if lo < k < hi: hs.append(h); r.append((k * sr / n / h) ** 2); wt.append(np.sqrt(S[k]))
    h = np.arange(1, count + 1)
    if len(hs) < 4: return h * f0
    hs, r, wt = np.array(hs, float), np.array(r), np.array(wt); best = (f0 ** 2, 0.0)
    for _ in range(6):
        A = np.stack([np.ones(len(hs)), hs ** 2], 1); s = np.sqrt(wt); c = np.linalg.lstsq(A * s[:, None], r * s, rcond=None)[0]
        d = np.abs(1200 / 2 * np.log2(np.maximum(A @ c, 1) / r)); wt = wt / (1 + (d / 5) ** 2); best = c
    a, b = best; b = float(np.clip(b / a, 0, 2e-3)); return h * np.sqrt(a) * np.sqrt(1 + b * h ** 2)

def rebuild(est, mix, sr, t0, notes, target, cents, win=.06, trust_mix=True, smooth=.02, rest=1.0, limit=8.0, top=12000):
    m = notes[target][2]; f0 = 440 * 2 ** ((m - 69 + (cents[target] or 0) / 100) / 12); N = len(est); hop = int(.004 * sr); W = int(sr * max(win, 3 / f0))
    fs = overtones(est, mix, sr, f0, max(1, int(min(top, .45 * sr) / f0 / 1.03))); f0 = fs[0]
    E, tg = tracks(est, sr, fs, W, hop); M, _ = tracks(mix, sr, fs, W, hop); near = 1.7 * sr / W
    clear = np.ones(E.shape, bool)
    for j, ((s, e, q), c) in enumerate(zip(notes, cents)):
        if j == target: continue
        fo = 440 * 2 ** ((q - 69 + (c or 0) / 100) / 12); k = np.maximum(1, np.round(fs / fo)); hit = (np.abs(k * fo - fs) < near) & (k <= 30)
        clear[np.ix_(hit, (tg > s - t0 - W / sr / 2) & (tg < e - t0 + .2))] = False
    dB = lambda z: 20 * np.log10(np.abs(z) + 1e-7)
    Z = E.copy()
    if trust_mix:
        gain = np.minimum(dB(M) - dB(E), limit); Z = np.where(clear, E * 0 + M * 10 ** ((dB(E) + gain - dB(M)) / 20), E)
    L = dB(Z); need = max(4, int(.04 / .004)); level = np.full(len(fs), np.nan); slope = np.full(len(fs), np.nan); mid = tg.mean()
    for i in range(len(fs)):
        ok = clear[i] & (tg > .03) & (tg < N / sr)
        if ok.sum() >= need:
            level[i] = np.median(L[i][ok])
            if ok.sum() >= 3 * need: slope[i] = np.clip(np.polyfit(tg[ok], L[i][ok], 1)[0], -80, 0)
    g = np.nanmedian(slope) if np.isfinite(slope).any() else -8.0; slope = np.where(np.isfinite(slope), slope, g); out = Z.copy()
    for i in range(len(fs)):
        ok = clear[i]
        if ok.all(): continue
        ph = np.unwrap(np.angle(Z[i]))
        if ok.sum() >= need:
            x = np.interp(tg, tg[ok], L[i][ok] - slope[i] * tg[ok]) + slope[i] * tg; phase = np.interp(tg, tg[ok], np.unwrap(ph[ok]))
        else:
            have = np.flatnonzero(np.isfinite(level)); have = have[np.abs(have - i) <= 3]
            guess = np.average(level[have], weights=np.exp(-np.abs(have - i))) if len(have) else np.median(L[i])
            seen = np.median(L[i]); goal = np.clip(guess, seen - 6, seen + 10); x = goal + slope[i] * (tg - mid); phase = np.full(len(tg), np.angle(Z[i].sum()))
        x = np.minimum(x, dB(M[i]).max() + 1); out[i] = np.where(ok, Z[i], 10 ** (x / 20) * np.exp(1j * phase))
    if smooth:                                                                # in amplitude, so nothing gets quieter
        late = np.clip((tg - .05) / .04, 0, 1); a = np.abs(out); a2 = gaussian_filter1d(a, smooth / .004, axis=1, mode="nearest"); a = a * (1 - late) + a2 * late
        u = out / (np.abs(out) + 1e-12); u2 = gaussian_filter1d(u.real, smooth / .004, axis=1) + 1j * gaussian_filter1d(u.imag, smooth / .004, axis=1); out = a * u2 / (np.abs(u2) + 1e-9)
    left = est - render(E, tg, fs, N, sr); t = np.arange(N) / sr; keep = rest + (1 - rest) * np.clip(1 - (t - .05) / .06, 0, 1)
    return (render(out, tg, fs, N, sr) + left * keep).astype(np.float32)
