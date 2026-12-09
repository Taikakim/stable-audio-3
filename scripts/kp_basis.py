"""kp_basis.py — Kant & Polansky (K&P) Basis Space, Morris Contour Reduction &
Hierarchical Temporal-Arrow Feature Pack for SA3 Melody Conditioning.

Implements the exact mathematical structure of:
  Kant & Polansky, "The Structure of Morphological Space" (Perspectives of New Music)
  Morris (1993), "New Directions in the Theory and Analysis of Musical Contour"

Key properties:
  1. Orthonormal zero-sum basis Q in R^{(L-1) x L} (DCT-II rows 1..L-1):
     isometric to full-rank Combinatorial Contour (CC) space up to 1/sqrt(L):
       ||Q m1 - Q m2||_2 == (1 / sqrt(L)) * ||C(m1) - C(m2)||_2
     Zero "impossible holes": every point in R^{L-1} is a valid full-rank contour.
  2. Polar decomposition:
     - unit direction u_hat = z / (||z|| + eps) -> pure K&P shape (angle theta),
       invariant to transposition AND positive interval scaling.
     - radial log-norm r = log(1 + ||z|| / 12) -> n-ary interval magnitude/resolution.
  3. Morris (1993) contour reduction prunes ornamental passing notes to structural
     maxima/minima turning points while preserving global extrema.
  4. Multi-horizon temporal arrows compare current pitch & local K&P shape against
     lookbacks delta in {8, 16, 32} latent frames (~0.75s, 1.5s, 3.0s).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=16)
def kp_orthonormal_basis(L: int) -> np.ndarray:
    """Return (L-1, L) orthonormal basis Q spanning the zero-sum subspace (Q @ 1 = 0, Q @ Q.T = I)."""
    if L < 2:
        raise ValueError(f"L must be >= 2, got {L}")
    n = np.arange(L, dtype=np.float64)[None, :]
    k = np.arange(1, L, dtype=np.float64)[:, None]
    Q = np.sqrt(2.0 / L) * np.cos(np.pi * k * (n + 0.5) / L)
    return Q


def kp_polar(morph: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, float]:
    """Map a length-L morph vector to (unit_shape (L-1,), log_radius scalar) in K&P Basis Space."""
    m = np.asarray(morph, dtype=np.float64).ravel()
    Q = kp_orthonormal_basis(m.size)
    z = Q @ m
    norm = float(np.linalg.norm(z))
    u = (z / norm) if norm > eps else np.zeros(m.size - 1, dtype=np.float64)
    r = float(np.log1p(norm / 12.0))
    return u, r


def morris_reduce(pitches: np.ndarray, max_iters: int = 32) -> np.ndarray:
    """Morris (1993) Contour Reduction Algorithm on a 1D sequence of pitches.

    Iteratively flags local maxima (p[i] >= neighbors) and local minima (p[i] <= neighbors),
    keeping endpoints, until no intermediate non-extremal passing notes remain.
    Returns integer indices into `pitches` of the structural skeleton.
    """
    p = np.asarray(pitches, dtype=np.float64).ravel()
    n = p.size
    if n <= 2:
        return np.arange(n, dtype=np.int64)

    idx = np.arange(n, dtype=np.int64)
    for _ in range(max_iters):
        m = idx.size
        if m <= 2:
            break
        vals = p[idx]
        keep = np.zeros(m, dtype=bool)
        keep[0] = True
        keep[-1] = True
        for i in range(1, m - 1):
            l, c, r = vals[i - 1], vals[i], vals[i + 1]
            is_max = (c >= l and c >= r) and (c > l or c > r)
            is_min = (c <= l and c <= r) and (c < l or c < r)
            if is_max or is_min:
                keep[i] = True
        if keep.all():
            break
        idx = idx[keep]
    return idx


def extract_note_events(skyline: np.ndarray, onset_frames: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Extract note event (frames, pitches) from a (T,) skyline (-1 unvoiced) + optional explicit onsets."""
    T = skyline.shape[0]
    v = skyline >= 0
    if onset_frames is not None:
        on_mask = np.zeros(T, dtype=bool)
        valid_on = onset_frames[(onset_frames >= 0) & (onset_frames < T)]
        on_mask[valid_on] = True
    else:
        on_mask = np.zeros(T, dtype=bool)
    prev = np.concatenate([[-1], skyline[:-1]])
    starts = v & ((skyline != prev) | on_mask)
    ev_f = np.flatnonzero(starts).astype(np.int64)
    ev_p = skyline[ev_f].astype(np.float64)
    return ev_f, ev_p


def build_contour_onset_array(skyline: np.ndarray, onset_frames: np.ndarray | None = None) -> np.ndarray:
    """(3, T) float16: [pitch_centered, voiced, onset_decay] for M1 ablation."""
    T = skyline.shape[0]
    out = np.zeros((3, T), dtype=np.float32)
    v = skyline >= 0
    if not v.any():
        return out.astype(np.float16)

    med = float(np.median(skyline[v]))
    out[0] = np.where(v, (skyline.astype(np.float32) - med) / 12.0, 0.0)
    out[1] = v.astype(np.float32)

    ev_f, _ = extract_note_events(skyline, onset_frames)
    onset = np.zeros(T, dtype=np.float32)
    for f in ev_f:
        onset[f] = 1.0
        if f + 1 < T and v[f + 1]:
            onset[f + 1] = max(onset[f + 1], 0.5)
    out[2] = onset
    return out.astype(np.float16)


def build_kp_hier_array(skyline: np.ndarray, onset_frames: np.ndarray | None = None) -> np.ndarray:
    """Build the 20-channel K&P Basis + Morris Skeleton + Temporal-Arrow feature pack (20, T) float16.

    Channel layout:
      [0]     voiced (0/1)
      [1]     onset (1.0 at note onset, 0.5 at +1 frame)
      [2]     log_ioi_ratio = tanh(log(IOI_k / IOI_{k-1}))
      [3..5]  u_loc (3D unit K&P shape over local L=4 note window [k-1,k,k+1,k+2])
      [6]     r_loc = log(1 + ||z_loc|| / 12)
      [7..11] u_struct (5D unit K&P shape over Morris-reduced L=6 extrema window)
      [12]    r_struct = log(1 + ||z_struct|| / 12)
      [13..18] temporal arrows at lags (8, 16, 32) frames:
               (tanh((p_t - p_{t-lag})/6), cos_sim(u_loc(t), u_loc(t-lag)))
      [19]    pitch_centered = (p_t - median(p)) / 12
    """
    T = skyline.shape[0]
    out = np.zeros((20, T), dtype=np.float32)
    v = skyline >= 0
    if not v.any():
        return out.astype(np.float16)

    out[0] = v.astype(np.float32)
    ev_f, ev_p = extract_note_events(skyline, onset_frames)
    n_ev = ev_f.size

    # [1] onset + [2] log IOI ratio
    onset = np.zeros(T, dtype=np.float32)
    ioi_ratio_f = np.zeros(T, dtype=np.float32)
    if n_ev >= 1:
        iois = np.diff(ev_f).astype(np.float64) if n_ev >= 2 else np.array([4.0])
        for k in range(n_ev):
            f0 = int(ev_f[k])
            f1 = int(ev_f[k + 1]) if k + 1 < n_ev else T
            onset[f0] = 1.0
            if f0 + 1 < T and v[f0 + 1]:
                onset[f0 + 1] = max(onset[f0 + 1], 0.5)
            if 1 <= k < n_ev - 1:
                rat = float(np.tanh(np.log(max(iois[k], 1.0) / max(iois[k - 1], 1.0))))
                ioi_ratio_f[f0:f1] = rat
    out[1] = onset
    out[2] = np.where(v, ioi_ratio_f, 0.0)

    # [3..6] Local L=4 note-grid K&P polar basis
    u_loc_f = np.zeros((3, T), dtype=np.float32)
    r_loc_f = np.zeros(T, dtype=np.float32)
    if n_ev >= 2:
        for k in range(n_ev):
            f0 = int(ev_f[k])
            f1 = int(ev_f[k + 1]) if k + 1 < n_ev else T
            idx4 = np.clip(np.array([k - 1, k, k + 1, k + 2]), 0, n_ev - 1)
            u, r = kp_polar(ev_p[idx4])
            u_loc_f[:, f0:f1] = u[:, None]
            r_loc_f[f0:f1] = r
    out[3:6] = np.where(v[None, :], u_loc_f, 0.0)
    out[6] = np.where(v, r_loc_f, 0.0)

    # [7..12] Scale 2: Morris-reduced structural skeleton (L=6)
    u_str_f = np.zeros((5, T), dtype=np.float32)
    r_str_f = np.zeros(T, dtype=np.float32)
    if n_ev >= 2:
        sk_idx = morris_reduce(ev_p)
        sk_f = ev_f[sk_idx]
        sk_p = ev_p[sk_idx]
        ns = sk_f.size
        for s in range(ns):
            f0 = int(sk_f[s]) if s > 0 else 0
            f1 = int(sk_f[s + 1]) if s + 1 < ns else T
            idx6 = np.clip(np.arange(s - 2, s + 4), 0, ns - 1)
            u, r = kp_polar(sk_p[idx6])
            u_str_f[:, f0:f1] = u[:, None]
            r_str_f[f0:f1] = r
    out[7:12] = np.where(v[None, :], u_str_f, 0.0)
    out[12] = np.where(v, r_str_f, 0.0)

    # [13..18] Scale 3: Long-range temporal arrows at lags 8, 16, 32
    sky_f = skyline.astype(np.float32)
    for li, lag in enumerate((8, 16, 32)):
        if lag < T:
            both_v = v[lag:] & v[:-lag]
            dp = np.zeros(T, dtype=np.float32)
            dp[lag:] = np.where(both_v, np.tanh((sky_f[lag:] - sky_f[:-lag]) / 6.0), 0.0)
            cs = np.zeros(T, dtype=np.float32)
            dot = (u_loc_f[:, lag:] * u_loc_f[:, :-lag]).sum(axis=0)
            cs[lag:] = np.where(both_v, np.clip(dot, -1.0, 1.0), 0.0)
            out[13 + 2 * li] = dp
            out[14 + 2 * li] = cs

    # [19] Optional centered pitch anchor
    med = float(np.median(skyline[v]))
    out[19] = np.where(v, (sky_f - med) / 12.0, 0.0)

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
