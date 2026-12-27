"""Like isolate.py, but each note's templates follow its pitch from frame to frame (vibrato, slides).
Own numpy version of pitch-informed harmonic NMF: the partials' places come from phase-derived frequencies."""
import numpy as np
from isolate import stft, istft

def lobe(x):
    """Magnitude of a Hann window's transform, x bins away from its peak."""
    x = np.abs(x).astype(np.float64); x = np.where(np.abs(x - 1) < 1e-4, 1 + 1e-4, x)
    return np.abs(np.sinc(x) / (1 - x * x)).astype(np.float32)

def follow(V, exact, f0, frames, n, sr, span=90, harmonics=10):
    """The note's pitch in each frame, in cents from f0, voted on by its partials."""
    F = V.shape[0]; r = np.arange(len(frames)); votes, weights = [], []
    for h in range(1, harmonics + 1):
        f = h * f0
        if f > min(6000, .45 * sr): break
        lo = max(1, int(np.floor(f * 2 ** (-span / 1200) * n / sr))); hi = min(F - 2, max(int(np.ceil(f * 2 ** (span / 1200) * n / sr)), lo + 2))
        band = V[lo:hi + 1][:, frames]; k = lo + band.argmax(0); mag = V[k, frames]
        peak = (mag >= V[k - 1, frames]) & (mag >= V[k + 1, frames])
        c = 1200 * np.log2(np.maximum(exact[k, frames], 1) / f)
        floor = np.median(V[max(1, lo - 15):hi + 16][:, frames], axis=0)
        ok = peak & (np.abs(c) < span) & (mag > 4 * floor)
        votes.append(np.where(ok, c, 0)); weights.append(np.where(ok, np.sqrt(mag), 0))
    votes, weights = np.array(votes), np.array(weights); grid = np.arange(-span, span + 1, 3.0)
    dens = (weights[None] * np.exp(-.5 * ((grid[:, None, None] - votes[None]) / 10) ** 2)).sum(1)      # grid x frames
    # The likeliest path that doesn't jump: a small Viterbi search over the grid.
    score = np.log(dens / (dens.max() + 1e-9) + 1e-3); step = -np.abs(grid[:, None] - grid[None]) / 25
    best = score[:, 0].copy(); back = np.zeros((len(frames), len(grid)), int)
    for t in range(1, len(frames)):
        total = best[None, :] + step; back[t] = total.argmax(1); best = total.max(1) + score[:, t]
    path = np.zeros(len(frames), int); path[-1] = best.argmax()
    for t in range(len(frames) - 1, 0, -1): path[t - 1] = back[t][path[t]]
    return grid[path]

def isolate_moving(mix, sr, notes, target, context=0.3, n=4096, hop=1024, harmonics=40, iterations=15, release=0.35, segment=0.25,
             detune=None, upto=None, moving=True, half=3, contour=None, hold=14, stretch=True):
    a = max(0, int((notes[target][0] - context) * sr)); b = min(len(mix), int((max(notes[target][1], upto or 0) + release + context) * sr))
    x = mix[a:b]; X = stft(x, n, hop); V = np.abs(X) + 1e-7; F, T = V.shape; d = 8
    later = mix[a + d:b + d]; later = np.pad(later, (0, len(x) - len(later)))
    k = np.arange(F)[:, None]; turn = np.angle(stft(later, n, hop) * np.conj(X)) - 2 * np.pi * k * d / n
    exact = (k / n + ((turn + np.pi) % (2 * np.pi) - np.pi) / (2 * np.pi * d)) * sr
    times = a / sr + np.arange(T) * hop / sr
    cell, idw, idg, phi, mine_e = [], [], [], [], []; nw = ng = 0; bands, gains, owner = [], [], []; heard = None
    flat = np.full(F, 0.02, np.float32) / (1 + np.arange(F) * sr / n / 3000)
    for j, (s, e, m) in enumerate(notes):
        if e + release < times[0] or s > times[-1]: continue
        lo, hi = s - n / sr / 2, e + release; frames = np.flatnonzero((times >= lo) & (times <= hi))
        g = np.exp(-0.5 * ((times - s - 0.01) / (n / sr / 4)) ** 2).astype(np.float32); g[g < 0.05] = 0
        if g.sum() > 0: bands.append(flat.copy()); gains.append(g * V.mean()); owner.append(j)
        if len(frames) == 0: continue
        cents0 = detune[j] if detune is not None and detune[j] is not None else 0
        f0 = 440 * 2 ** ((m - 69 + cents0 / 100) / 12)
        cents = follow(V, exact, f0, frames, n, sr) if moving else np.zeros(len(frames))
        if moving and np.ptp(np.percentile(cents, [10, 90])) < hold: cents = np.full(len(frames), np.median(cents))  # steady: don't chase noise
        if j == target: heard = (times[frames], cents)
        H = np.arange(1, harmonics + 1); centers = H[:, None] * f0 * 2 ** (cents[None] / 1200) * n / sr            # h x t, in bins
        if stretch:                                       # where each partial really is, on the whole (strings are stiff)
            for q in range(harmonics):
                if centers[q].max() > min(12000, sr / 2 - 200) * n / sr or len(frames) < 3: break
                around = np.round(centers[q]).astype(int)[None] + np.arange(-3, 4)[:, None]; around = np.clip(around, 1, F - 2)
                top = around[V[around, frames[None]].argmax(0), np.arange(len(frames))]; dev = 1200 * np.log2(np.maximum(exact[top, frames], 1) * n / sr / centers[q])
                is_peak = (V[top, frames] >= V[top - 1, frames]) & (V[top, frames] >= V[top + 1, frames]) & (np.abs(dev) < 45)
                if is_peak.sum() >= max(3, len(frames) // 3):
                    m = np.median(dev[is_peak])
                    if np.median(np.abs(dev[is_peak] - m)) < 8: centers[q] *= 2 ** (m / 1200)                     # only if the frames agree
        good = centers < min(12000, sr / 2 - 200) * n / sr
        seg = np.minimum(((times[frames] - times[frames[0]]) / segment).astype(int), 10 ** 6); S = seg.max() + 1
        hh, tt = np.nonzero(good); c = centers[hh, tt]; base = np.round(c).astype(int)
        for o in range(-half, half + 1):
            kk = base + o; p = lobe(kk - c); ok = (kk > 0) & (kk < F) & (p > 1e-3)
            cell.append((kk * T + frames[tt])[ok]); idw.append((nw + seg[tt] * harmonics + hh)[ok]); idg.append((ng + tt)[ok]); phi.append(p[ok]); mine_e.append(np.full(ok.sum(), j == target))
        nw += S * harmonics; ng += len(frames)
    bands.append(flat.copy()); gains.append(np.full(T, V.mean(), np.float32)); owner.append(-1)
    cell, idw, idg, phi, mine_e = map(np.concatenate, (cell, idw, idg, phi, mine_e)); owner = np.array(owner)
    w = 1.0 / (np.arange(nw) % harmonics + 1); g = np.full(ng, V.mean()); B, G = np.array(bands).T, np.array(gains); v = V.ravel()
    for _ in range(iterations):
        for which in "wg":
            part = phi * w[idw] * g[idg]; model = np.bincount(cell, part, F * T) + (B @ G).ravel() + 1e-7
            R = v / model; r = R[cell] * phi; R = R.reshape(F, T)
            if which == "w":
                w *= np.bincount(idw, r * g[idg], nw) / (np.bincount(idw, phi * g[idg], nw) + 1e-9)
                B *= (R @ G.T) / (G.sum(1)[None] + 1e-7)
            else:
                g *= np.bincount(idg, r * w[idw], ng) / (np.bincount(idg, phi * w[idw], ng) + 1e-9)
                G *= (B.T @ R) / (B.sum(0)[:, None] + 1e-7)
    part = phi * w[idw] * g[idg]; tonal = np.bincount(cell, part, F * T).reshape(F, T); mine = np.bincount(cell[mine_e], part[mine_e], F * T).reshape(F, T)
    total = tonal + B @ G + 1e-7; est = mine + B[:, owner == target] @ G[owner == target]
    est = est + (B[:, owner == -1] @ G[owner == -1]) * (mine.sum(0) / (tonal.sum(0) + 1e-7))[None]
    y = istft(X * np.clip(est / total, 0, 1).astype(np.float32), n, hop, len(x)), a
    return (*y, heard) if contour else y
