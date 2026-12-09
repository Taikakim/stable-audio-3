# Owner: WINTERMUTE (created 2026-12-09)
"""kp_dial.py -- the Kant & Polansky "resolution n" detail dial for the contourC_onset melody stream.

K&P (Perspectives of New Music, "The Structure of Morphological Space"): an n-ary contour keeps the ORDER of all notes and
clips the size of each rank difference at n; n = 1 is plain up/down/same over all note pairs, n -> infinity is the melody
itself (full rank). For a scalar line the same idea is: take the line's distinct pitch levels, keep their order, and cap each
gap between NEIGHBOURING levels at n semitones. Every coarser version is a monotone squeeze of the finer one, so a request at
n is always satisfied by a melody that matches it more finely (K&P's nested "parent/child" classes).

Stream: contourC_onset is (3, T) [ (p - median)/12 on voiced frames, voiced, onset decay ]. The dial pack adds a 4th channel,
the dial code 1/n (0 = full detail), constant over the crop, so the model knows how strictly the line was given and the user
can choose at inference: 0 -> "follow my intervals", 1 -> "follow the up/down shape only".
The level nearest the median (0) keeps its value, so full detail (n = None) returns the stream unchanged.
"""
from __future__ import annotations

import numpy as np

DIAL_NS = (1, 2, 3, 5)          # semitone caps sampled in training; None = full detail
P_FULL = 0.4                    # training share of items given at full detail


def dial_code(n) -> float:
    return 0.0 if not n else 1.0 / float(n)


def squeeze_semitones(s: np.ndarray, voiced: np.ndarray, n) -> np.ndarray:
    """s: semitones relative to the median (any float); returns s with neighbouring-level gaps capped at n."""
    if not n or not voiced.any():
        return s.copy()
    q = np.round(s * 2.0) / 2.0                       # stored as fp16 /12; levels sit on half semitones (median may be x.5)
    levels = np.unique(q[voiced])
    if len(levels) < 2:
        return s.copy()
    new = np.concatenate([[0.0], np.cumsum(np.minimum(np.diff(levels), float(n)))])
    a = int(np.argmin(np.abs(levels)))                # anchor: the level nearest the median keeps its value
    new = new - new[a] + levels[a]
    out = s.copy()
    idx = np.searchsorted(levels, q[voiced])
    out[voiced] = new[idx]
    return out


def apply_dial(co3: np.ndarray, n) -> np.ndarray:
    """(3, L) contourC_onset slice -> (4, L) float32 dial stream at resolution n (None/0 = full)."""
    co = np.asarray(co3, dtype=np.float32)
    v = co[1] > 0.5
    out = np.zeros((4, co.shape[1]), dtype=np.float32)
    out[0] = np.where(v, squeeze_semitones(co[0] * 12.0, v, n) / 12.0, 0.0)
    out[1:3] = co[1:3]
    out[3] = dial_code(n)
    return out


def sample_n(rng=np.random):
    return None if rng.random() < P_FULL else int(rng.choice(DIAL_NS))


if __name__ == "__main__":     # self-check
    s = np.array([0, 2, 7, 12, 7, 0, -5, -5, 0], dtype=np.float32)
    v = np.ones_like(s, dtype=bool)
    for n in (None, 1, 2, 3, 5, 12):
        r = squeeze_semitones(s, v, n)
        assert np.array_equal(np.sign(np.diff(r)), np.sign(np.diff(s))), n      # order of neighbours kept
        assert all(np.sign(r[i] - r[j]) == np.sign(s[i] - s[j]) for i in range(len(s)) for j in range(len(s))), n  # all pairs kept
        print(n, r.tolist())
    assert np.array_equal(squeeze_semitones(s, v, None), s) and np.array_equal(squeeze_semitones(s, v, 12), s)
    co = np.stack([s / 12, v.astype(np.float32), np.zeros_like(s)])
    assert np.allclose(apply_dial(co, None)[:3], co) and apply_dial(co, 2)[3, 0] == 0.5
    print("ok")
