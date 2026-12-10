"""RelSz 0.5.0 inference: spectra, the two network ensembles and the two-key alarm.

Two scores are computed for every second of a recording:
  key 1: the nine networks of version 0.3.0 on the relative spectrum, probabilities averaged;
  key 2: the nine networks of version 0.4.0 on the relative and standardised absolute spectra, taking the minimum
         over the 19 runs that each leave one electrode out.
No alarm is raised in the first 60 s. After that the alarm is on while the 3 s trailing means of both keys are at or
above 0.8. The rule was chosen on the TUSZ development set by two-fold cross-validation over patients.

Weight files are named by ensemble: p4-* are the 0.3.0 networks and p6-* the 0.4.0 networks.
"""
import functools
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from scipy.signal import butter, sosfilt

FS, WIN, NB, RF = 256, 512, 40, 27
E19 = ("Fp1", "F3", "C3", "P3", "O1", "F7", "T3", "T5", "Fz", "Cz", "Pz", "Fp2", "F4", "C4", "P4", "O2", "F8", "T4", "T6")
DBANANA = ("Fp1-F3", "F3-C3", "C3-P3", "P3-O1", "Fp1-F7", "F7-T3", "T3-T5", "T5-O1", "Fz-Cz", "Cz-Pz",
           "Fp2-F4", "F4-C4", "C4-P4", "P4-O2", "Fp2-F8", "F8-T4", "T4-T6", "T6-O2")
LEFT, RIGHT = list(range(0, 8)), list(range(10, 18))  # left and right chains in DBANANA order
T1, T2, SMOOTH, HOLD = 0.8, 0.8, 3, 1  # alarm rule: key-1 threshold, key-2 threshold, smoothing (s), hold (s)
WARMUP_S = 60  # no alarm in a file's first minute; the trailing baseline does not exist yet


def bipolar_matrix():
    M = np.zeros((len(DBANANA), len(E19)), np.float32)
    for i, p in enumerate(DBANANA):
        a, b = p.split("-")
        M[i, E19.index(a)], M[i, E19.index(b)] = 1, -1
    return M


def relative(a, minutes=5, block=10):
    """a[t] minus the median of the (up to) `minutes` of completed `block`-second block means ending at or before t."""
    n, F = a.shape
    nb = n // block
    bm = a[: nb * block].reshape(nb, block, F).mean(1)
    k = minutes * 60 // block
    ref_b = np.empty((nb, F), a.dtype)
    for j in range(nb):
        ref_b[j] = np.median(bm[max(0, j - k + 1): j + 1], axis=0)
    t = np.arange(n)
    j = (t + 1) // block - 1
    ref = np.where((j >= 0)[:, None], ref_b[np.clip(j, 0, max(nb - 1, 0))] if nb else a[:1], a[:1])
    return a - ref


def spectra(x, chunk=3600):
    """x: (C, T) bipolar uV at 256 Hz -> (abs, rel), each (n_sec, C, 40) float16, the precision used in training:
    absolute log power (missing channels zero) and relative log power (clipped +/-20)."""
    sos = butter(4, [0.5, 70], btype="band", fs=FS, output="sos")
    valid = np.abs(x).sum(1) > 0
    x = sosfilt(sos, x.astype(np.float64), axis=1).astype(np.float32)
    C, T = x.shape
    n = T // FS
    pad = np.concatenate([np.zeros((C, WIN - FS), np.float32), x[:, : n * FS]], 1)
    xt = torch.from_numpy(pad)
    hann = torch.hann_window(WIN, periodic=False)
    f = torch.fft.rfftfreq(WIN, 1 / FS)
    keep = (f >= 0.5) & (f < 0.5 + NB)
    band = torch.clamp(((f - 0.5) // 1).long(), -1, NB)
    M = torch.zeros(NB, len(f))
    M[band[keep], torch.nonzero(keep).squeeze(1)] = 1
    M = M / M.sum(1, keepdim=True)
    out = []
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        w = xt[:, s * FS: (e - 1) * FS + WIN].unfold(1, WIN, FS)
        w = w - w.mean(-1, keepdim=True)
        P = torch.fft.rfft(w * hann, dim=-1).abs() ** 2
        out.append(torch.log(P @ M.T + 1e-3).permute(1, 0, 2).numpy())
    L = np.concatenate(out, 0) if out else np.zeros((0, C, NB), np.float32)
    R = relative(L.reshape(n, C * NB)).reshape(n, C, NB) if n else L.copy()
    R[:, ~valid] = 0
    L[:, ~valid] = 0
    return L.astype(np.float16), np.clip(R, -20, 20).astype(np.float16)


def model_input(A, R):
    """(abs, rel) float16 -> (n, 18, 80) float32: relative spectrum followed by the standardised absolute one."""
    st = _stats()
    ab = np.asarray(A, np.float32)
    v = (np.abs(ab).sum((0, 2)) > 0)[None, :, None]
    z = np.clip(((ab - st["mu"]) / st["sd"]) * v, -20, 20)
    return np.concatenate([np.asarray(R, np.float32), z], 2)


WEIGHTS = os.path.join(os.path.dirname(os.path.realpath(__file__)), "weights")


@functools.lru_cache(maxsize=None)
def _stats():
    """Per-band mean and SD of the absolute spectrum on the training set."""
    with open(os.path.join(WEIGHTS, "abs_stats.json")) as f:
        d = json.load(f)
    return dict(mu=np.array(d["mu"], np.float32)[None, None, :], sd=np.array(d["sd"], np.float32)[None, None, :])


# for each of the 19 electrodes, the bipolar derivations it takes part in
ELECTRODES = sorted({e for p in DBANANA for e in p.split("-")})
ELEC_CH = [[i for i, p in enumerate(DBANANA) if e in p.split("-")] for e in ELECTRODES]


class CausalConv(nn.Module):
    def __init__(self, cin, cout, k, dil):
        super().__init__()
        self.pad = (k - 1) * dil
        self.conv = nn.Conv1d(cin, cout, k, dilation=dil)

    def forward(self, x):
        return self.conv(Fn.pad(x, (self.pad, 0)))


class Block(nn.Module):
    def __init__(self, d, k, dil):
        super().__init__()
        self.c1, self.c2 = CausalConv(d, d, k, dil), CausalConv(d, d, 1, 1)
        self.n = nn.LayerNorm(d)

    def forward(self, x):
        return x + self.c2(Fn.gelu(self.n(self.c1(x).transpose(1, 2)).transpose(1, 2)))


class Net(nn.Module):
    def __init__(self, nf=40, d=48):
        super().__init__()
        self.freq = nn.Sequential(nn.Conv1d(1, 16, 5, padding=2), nn.GELU(), nn.Conv1d(16, 32, 5, stride=2, padding=2),
                                  nn.GELU(), nn.Conv1d(32, 32, 3, stride=2, padding=1), nn.GELU(), nn.Flatten(),
                                  nn.Linear(32 * (nf // 4), d))
        self.chan = nn.Sequential(Block(d, 5, 1), Block(d, 5, 2))
        self.mix = nn.Conv1d(2 * d, d, 1)
        self.pool = nn.Sequential(Block(d, 3, 1), Block(d, 3, 2), Block(d, 3, 4))
        self.head = nn.Conv1d(d, 1, 1)

    def forward(self, x, valid):
        B, T, C, F = x.shape
        e = self.freq(x.reshape(B * T * C, 1, F)).reshape(B, T, C, -1)
        e = self.chan(e.permute(0, 2, 3, 1).reshape(B * C, -1, T)).reshape(B, C, -1, T)
        m = valid[:, :, None, None].to(e.dtype)
        mean = (e * m).sum(1) / m.sum(1).clamp(min=1)
        mx = e.masked_fill(m == 0, -1e4).max(1).values
        mx = torch.where(m.sum(1) > 0, mx, torch.zeros_like(mx))
        return self.head(self.pool(self.mix(torch.cat([mean, mx], 1)))).squeeze(1)


def asym(x):
    """x: (..., T, 18, F) -> (..., T, 16, F): left-minus-right and right-minus-left for the 8 homologous pairs; a pair
    is zero if either member is absent (all-zero) in the window."""
    a, b = x[..., LEFT, :], x[..., RIGHT, :]
    ok = ((a.abs().sum((-3, -1), keepdim=True) > 0) & (b.abs().sum((-3, -1), keepdim=True) > 0)).to(x.dtype)
    d = (a - b) * ok
    return torch.cat([d, -d], -2)


class NetA(Net):
    """Net plus a second branch (own frequency encoder and temporal layers) over the asymmetry pseudo-channels."""

    def __init__(self, nf=40, d=48):
        super().__init__(nf, d)
        self.freq_a = nn.Sequential(nn.Conv1d(1, 16, 5, padding=2), nn.GELU(), nn.Conv1d(16, 32, 5, stride=2, padding=2),
                                    nn.GELU(), nn.Conv1d(32, 32, 3, stride=2, padding=1), nn.GELU(), nn.Flatten(),
                                    nn.Linear(32 * (nf // 4), d))
        self.chan_a = nn.Sequential(Block(d, 5, 1), Block(d, 5, 2))
        self.mix = nn.Conv1d(4 * d, d, 1)

    def pooled(self, x, valid, freq, chan):
        B, T, C, F = x.shape
        e = freq(x.reshape(B * T * C, 1, F)).reshape(B, T, C, -1).permute(0, 2, 3, 1).reshape(B * C, -1, T)
        e = chan(e).reshape(B, C, -1, T)
        m = valid[:, :, None, None].to(e.dtype)
        mean = (e * m).sum(1) / m.sum(1).clamp(min=1)
        mx = e.masked_fill(m == 0, -1e4).max(1).values
        return torch.cat([mean, torch.where(m.sum(1) > 0, mx, torch.zeros_like(mx))], 1)

    def forward(self, x, valid):
        xa = asym(x)
        h = torch.cat([self.pooled(x, valid, self.freq, self.chan),
                       self.pooled(xa, xa.abs().sum((1, 3)) > 0, self.freq_a, self.chan_a)], 1)
        return self.head(self.pool(self.mix(h))).squeeze(1)


@functools.lru_cache(maxsize=None)
def _load(prefix, nf):
    """The nine networks of one ensemble: three architectures, three seeds each."""
    models = []
    for tag, cls in ((f"{prefix}-net", Net), (f"{prefix}-neta", NetA), (f"{prefix}-netaux", Net)):
        for s in (0, 1, 2):
            m = cls(nf=nf)
            m.load_state_dict(torch.load(os.path.join(WEIGHTS, f"{tag}_s{s}.pt"), map_location="cpu"))
            models.append(m.eval())
    return models


def load_models():
    """Version 0.4.0 networks (80 inputs per channel)."""
    return _load("p6", 80)


def load_models4():
    """Version 0.3.0 networks (40 inputs per channel)."""
    return _load("p4", 40)


@torch.no_grad()
def _ensemble_mean(models, x, chunk):
    """Mean probability of the networks for x (n, 18, F). Long recordings are scored in chunks, each preceded by
    RF seconds of context so that every output sees its full receptive field."""
    valid = torch.from_numpy(np.abs(x).sum((0, 2)) > 0)[None]
    out = np.zeros(len(x), np.float32)
    for m in models:
        probs = []
        for a in range(0, len(x), chunk):
            lo = max(0, a - RF)
            xt = torch.from_numpy(x[lo: a + chunk])[None]
            probs.append(torch.sigmoid(m(xt, valid))[0, a - lo:].numpy())
        out += (np.concatenate(probs) if probs else 0) / len(models)
    return out


def score_p4(R, chunk=4096):
    """Key 1: mean of the nine 0.3.0 networks on the relative spectrum (n, 18, 40)."""
    return _ensemble_mean(load_models4(), np.asarray(R, np.float32), chunk)


def score9(x, chunk=4096):
    """x: (n, 18, 80) model input -> mean probability of the nine 0.4.0 networks, (n,)."""
    return _ensemble_mean(load_models(), np.asarray(x, np.float32), chunk)


def score_reference(A, R):
    """Key 2 as computed up to 0.5.0, kept for checks: minimum over the 19 leave-one-electrode-out runs of the
    nine-network mean, one full pass per run."""
    best = None
    for chs in ELEC_CH:
        Aj, Rj = np.array(A), np.array(R)
        Aj[:, chs] = 0
        Rj[:, chs] = 0
        p = score9(model_input(Aj, Rj))
        best = p if best is None else np.minimum(best, p)
    return best


def _pool(e, m):
    """e: (1, C, d, T) embeddings; m: (R, C) validity per run -> (R, 2d, T), the pooling of Net.forward / NetA.pooled."""
    mm = m[:, :, None, None].to(e.dtype)
    mean = (e * mm).sum(1) / mm.sum(1).clamp(min=1)
    mx = e.expand(m.shape[0], -1, -1, -1).masked_fill(mm == 0, -1e4).max(1).values
    mx = torch.where(mm.sum(1) > 0, mx, torch.zeros_like(mx))
    return torch.cat([mean, mx], 1)


def _embed(x, freq, chan):
    """Per-channel embeddings (1, C, d, T): the frequency encoder and temporal layers see one channel at a time."""
    B, T, C, F = x.shape
    e = freq(x.reshape(B * T * C, 1, F)).reshape(B, T, C, -1)
    return chan(e.permute(0, 2, 3, 1).reshape(B * C, -1, T)).reshape(B, C, -1, T)


@torch.no_grad()
def score(A, R, chunk=4096):
    """Key 2: minimum over the 19 leave-one-electrode-out runs of the nine-network mean. Same output as
    score_reference (to float rounding), several times faster: a kept channel's embedding is the same in all 19 runs,
    so each network embeds every channel once per chunk and only the pooling over channels is repeated 19 times.
    Chunks and context are those of score9 (asym() decides per chunk whether a pair is absent)."""
    x_full = model_input(A, R)
    n, C, _ = x_full.shape
    present = np.abs(x_full).sum((0, 2)) > 0
    keep = np.ones((len(ELEC_CH), C), bool)
    for j, chs in enumerate(ELEC_CH):
        keep[j, chs] = False
    valid = torch.from_numpy(present[None, :] & keep)
    keep_t = torch.from_numpy(keep)
    pair_keep = keep_t[:, LEFT] & keep_t[:, RIGHT]
    pair_keep = torch.cat([pair_keep, pair_keep], 1)  # asym() returns left-right then right-left
    models = load_models()
    out = np.zeros((len(ELEC_CH), n), np.float32)
    for m in models:
        probs = []
        for a in range(0, n, chunk):
            lo = max(0, a - RF)
            xt = torch.from_numpy(np.asarray(x_full[lo: a + chunk], np.float32))[None]
            h = _pool(_embed(xt, m.freq, m.chan), valid)
            if isinstance(m, NetA):
                xa = asym(xt)
                h = torch.cat([h, _pool(_embed(xa, m.freq_a, m.chan_a), (xa.abs().sum((1, 3)) > 0) & pair_keep)], 1)
            probs.append(torch.sigmoid(m.head(m.pool(m.mix(h))).squeeze(1))[:, a - lo:].numpy())
        out += (np.concatenate(probs, 1) if probs else 0) / len(models)
    return out.min(0)


def causal_mean(p, k):
    """Mean of the last `k` seconds ending at t (fewer at the start of the file)."""
    c = np.cumsum(np.concatenate([[0.0], p.astype(np.float64)]))
    t = np.arange(1, len(p) + 1)
    lo = np.maximum(0, t - k)
    return ((c[t] - c[lo]) / (t - lo)).astype(np.float32)


def _latch(on, consecutive):
    """The alarm turns on once `on` has held for `consecutive` seconds and turns off when it stops holding."""
    m = np.zeros(len(on), np.uint8)
    run, state = 0, False
    for i, v in enumerate(on):
        run = run + 1 if v else 0
        if not state and run >= consecutive:
            state = True
        elif state and not v:
            state = False
        m[i] = state
    return m


def alarm_mask(p, threshold=0.4, smooth=3, consecutive=5):
    """Single-score alarm rule of the earlier versions. The alarm turns on at second t once the `smooth`-second
    trailing mean of p has been >= threshold for `consecutive` seconds ending at t, and stays on while it is
    >= threshold. Uses only data up to t (no back-dating)."""
    return _latch(causal_mean(p, smooth) >= threshold, consecutive)


def detect(data, montage_is_bipolar):
    """data: (19, T) unipolar in E19 order, or (18, T) bipolar in DBANANA order; 256 Hz. Returns a 1 Hz alarm mask."""
    x = np.asarray(data, dtype=np.float32)
    if not montage_is_bipolar:
        x = bipolar_matrix() @ x
    A, R = spectra(x)
    k1 = causal_mean(score_p4(R), SMOOTH) >= T1
    k2 = causal_mean(score(A, R), SMOOTH) >= T2
    ok = k1 & k2
    ok[:WARMUP_S] = False
    return _latch(ok, HOLD)
