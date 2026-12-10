"""score() must give the same detect() output as score_reference(), the key-2 code of 0.5.0, on real EEG.
python -I tests/check_fast.py BIDS_EDF   (A: first 1500 s; B: first 900 s, electrode T3 flat 300-600 s; C: whole file, all zero 200-1500 s)"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from epilepsy2bids.eeg import Eeg  # noqa: E402

import relsz.model as M  # noqa: E402

eeg = Eeg.loadEdfAutoDetectMontage(edfFile=sys.argv[1])
bip = eeg.montage is Eeg.Montage.BIPOLAR
fast = M.score
cases = {"A 1500 s": eeg.data[:, : 1500 * 256].copy(), "B 900 s, T3 flat 300-600 s": eeg.data[:, : 900 * 256].copy()}
if not bip:
    cases["B 900 s, T3 flat 300-600 s"][M.E19.index("T3"), 300 * 256: 600 * 256] = 0
# C: a recording dropout (every channel zero) longer than a 1024 s chunk, inside one 4096 s chunk
c = eeg.data.copy()
c[:, 200 * 256: 1500 * 256] = 0
cases["C full file, all channels zero 200-1500 s"] = c
for name, data in cases.items():
    x = np.asarray(data, np.float32)
    A, R = M.spectra(M.bipolar_matrix() @ x if not bip else x)
    t = time.time(); k2f = fast(A, R); tf = time.time() - t
    t = time.time(); k2r = M.score_reference(A, R); tr = time.time() - t
    M.score = lambda *_: k2f  # detect() with each key-2 result already computed above
    mf = M.detect(data, bip)
    M.score = lambda *_: k2r
    mr = M.detect(data, bip)
    M.score = fast
    print(f"{name}: key2 max diff {float(np.abs(k2f - k2r).max()):.2e}; alarm equal {int((mf == mr).sum())}/{len(mr)} s, "
          f"alarm s {int(mf.sum())} vs {int(mr.sum())}; key2 time fast {tf:.0f} s vs published {tr:.0f} s", flush=True)
