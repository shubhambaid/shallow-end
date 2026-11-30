"""Depth metrics: accuracy vs ground truth, fidelity vs a reference prediction, edges, focal, temporal.

Conventions
- Predictions are focal-normalized inverse depth ``inv`` (as the model outputs) plus a focal length ``f_px``;
  metric depth is ``f_px / (W * inv)`` and is infinite where ``inv == 0`` (sky).
- Ground-truth metrics are computed on the dataset's valid mask only, in metric depth, with no alignment for the
  headline ("metric"), and separately after per-image alignment ("aligned").
- Fidelity metrics compare a variant with the reference on the same input, in inverse depth (bounded where depth
  is infinite), over pixels where the reference is finite and positive.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8


def depth_from_inverse(inv: np.ndarray, f_px: float, width: int | None = None) -> np.ndarray:
    width = inv.shape[-1] if width is None else width
    with np.errstate(divide="ignore"):
        return f_px / (width * inv.astype(np.float64))


# ---------------------------------------------------------------- accuracy vs ground truth


def gt_metrics(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, max_depth: float | None = None) -> dict[str, float]:
    """AbsRel, RMSE, log RMSE, delta1-3 of metric depth ``pred`` vs ``gt`` on ``valid``.

    Predictions are clipped to the dataset's evaluation range [1e-3, max_depth]; infinite depth (sky predicted where
    the GT has a surface) is placed at max_depth, as in the paper (Table 8 note). Without a cap, a 1e6 m stand-in
    would dominate RMSE and AbsRel."""
    p = pred[valid].astype(np.float64)
    g = gt[valid].astype(np.float64)
    cap = 1e6 if max_depth is None else float(max_depth)
    p = np.clip(np.where(np.isfinite(p), p, cap), 1e-3, cap)
    ratio = np.maximum(p / g, g / p)
    return {
        "abs_rel": float(np.mean(np.abs(p - g) / g)),
        "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
        "rmse_log": float(np.sqrt(np.mean((np.log(p) - np.log(g)) ** 2))),
        "delta1": float(np.mean(ratio < 1.25)),
        "delta2": float(np.mean(ratio < 1.25**2)),
        "delta3": float(np.mean(ratio < 1.25**3)),
        "n_pixels": int(valid.sum()),
    }


def fit_affine_inverse(inv: np.ndarray, inv_gt: np.ndarray, keep: float = 0.8, iters: int = 3) -> tuple[float, float]:
    """Trimmed least-squares scale and shift in inverse-depth space (paper Appendix F.3): keep the ``keep``
    fraction of pixels with the smallest squared residuals."""
    x, y = inv.astype(np.float64), inv_gt.astype(np.float64)
    sel = np.ones_like(x, dtype=bool)
    s, t = 1.0, 0.0
    for _ in range(iters):
        A = np.stack([x[sel], np.ones(sel.sum())], axis=1)
        s, t = np.linalg.lstsq(A, y[sel], rcond=None)[0]
        r = (s * x + t - y) ** 2
        sel = r <= np.quantile(r, keep)
    return float(s), float(t)


def aligned_metrics(inv: np.ndarray, gt: np.ndarray, valid: np.ndarray, max_depth: float | None = None) -> dict[str, float]:
    """Relative accuracy: per-image affine fit in inverse depth, then depth metrics; plus median scaling."""
    inv_gt = 1.0 / gt[valid].astype(np.float64)
    x = inv[valid].astype(np.float64)
    s, t = fit_affine_inverse(x, inv_gt)
    aligned = np.full(gt.shape, np.inf)
    aligned_inv = np.maximum(s * inv.astype(np.float64) + t, EPS)
    aligned[valid] = 1.0 / aligned_inv[valid]
    out = {f"affine_{k}": v for k, v in gt_metrics(aligned, gt, valid, max_depth).items() if k != "n_pixels"}
    out["affine_scale"], out["affine_shift"] = s, t
    return out


def median_scaled_metrics(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, max_depth: float | None = None) -> dict[str, float]:
    p = pred[valid]
    fin = np.isfinite(p)
    scale = float(np.median(gt[valid][fin]) / np.median(p[fin])) if fin.any() else 1.0
    out = {f"medscale_{k}": v for k, v in gt_metrics(pred * scale, gt, valid, max_depth).items() if k != "n_pixels"}
    out["medscale_scale"] = scale
    return out


# ---------------------------------------------------------------- boundaries (Depth Pro, Bochkovskii et al. 2025)
# Same definitions as apple/ml-depth-pro src/depth_pro/eval/boundary_metrics.py (SI_boundary_F1): occluding
# contours between 4-neighbours whose inverse-depth ratio exceeds t, F1 per direction averaged, weighted over
# 10 thresholds t in [1.05, 1.25] with weights proportional to t. Verified equal to the original in tests.


def _fgbg(d: np.ndarray, t: float) -> tuple[np.ndarray, ...]:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (
            (d[:, :-1] / d[:, 1:]) > t,
            (d[:-1, :] / d[1:, :]) > t,
            (d[:, 1:] / d[:, :-1]) > t,
            (d[1:, :] / d[:-1, :]) > t,
        )


def boundary_f1_at(pr: np.ndarray, gt: np.ndarray, t: float) -> float:
    P, G = _fgbg(pr, t), _fgbg(gt, t)
    r = 0.25 * sum(np.count_nonzero(p & g) / max(np.count_nonzero(g), 1) for p, g in zip(P, G))
    p_ = 0.25 * sum(np.count_nonzero(p & g) / max(np.count_nonzero(p), 1) for p, g in zip(P, G))
    return 0.0 if r + p_ == 0 else 2 * r * p_ / (r + p_)


def si_boundary_f1(pred_depth: np.ndarray, target_depth: np.ndarray, t_min=1.05, t_max=1.25, n=10) -> float:
    thresholds = np.linspace(t_min, t_max, n)
    weights = thresholds / thresholds.sum()
    pi = 1.0 / np.clip(pred_depth, 1e-6, None)
    ti = 1.0 / np.clip(target_depth, 1e-6, None)
    return float(sum(w * boundary_f1_at(pi, ti, t) for t, w in zip(thresholds, weights)))


def edge_f1_pooled(pred_depth: np.ndarray, ref_depth: np.ndarray, t_min=1.05, t_max=1.25, n=10) -> float:
    """Edge agreement for fidelity: the same occluding-contour edges as si_boundary_f1, but true positives,
    predicted and reference edges are pooled over the 4 directions and 10 thresholds before computing F1.
    Identical maps give exactly 1.0 (si_boundary_f1 does not: a direction or threshold with no edges contributes
    zero recall), so this is the edge metric for variant-vs-reference comparisons."""
    pi = 1.0 / np.clip(pred_depth, 1e-6, None)
    ri = 1.0 / np.clip(ref_depth, 1e-6, None)
    tp = npred = nref = 0
    for t in np.linspace(t_min, t_max, n):
        for p, r in zip(_fgbg(pi, t), _fgbg(ri, t)):
            tp += np.count_nonzero(p & r)
            npred += np.count_nonzero(p)
            nref += np.count_nonzero(r)
    if npred == 0 and nref == 0:
        return 1.0
    return float(2 * tp / max(npred + nref, 1))


# ---------------------------------------------------------------- fidelity vs a reference prediction


def fidelity(inv: np.ndarray, inv_ref: np.ndarray, f_px: float | None = None, f_ref: float | None = None) -> dict:
    """Variant vs reference on the same input. Inverse depths are focal-normalized; with focals, compares metric
    depth too (so a focal change shows up), else compares the network output alone."""
    a = inv.astype(np.float64)
    b = inv_ref.astype(np.float64)
    m = np.isfinite(b) & (b > 1e-6) & np.isfinite(a)
    if f_px is not None and f_ref is not None:
        a = a * (f_ref / f_px)  # metric depth ratio d/d_ref = (f/f_ref) * (inv_ref/inv)
    rel = np.abs(a[m] - b[m]) / b[m]  # |1/d - 1/d_ref| / (1/d_ref) == |d_ref/d - 1|
    ratio = np.maximum(a[m] / np.maximum(b[m], EPS), b[m] / np.maximum(a[m], EPS))
    out = {
        "absrel_inv": float(np.abs(a[m] - b[m]).sum() / b[m].sum()),
        "rel_inv_median": float(np.median(rel)),
        "rel_inv_p95": float(np.percentile(rel, 95)),
        "rel_inv_max": float(rel.max()),
        "delta_1.01": float(np.mean(ratio < 1.01)),
        "delta_1.05": float(np.mean(ratio < 1.05)),
        "delta_1.25": float(np.mean(ratio < 1.25)),
        "max_abs_inv": float(np.abs(a[m] - b[m]).max()),
        "edge_f1_vs_ref": edge_f1_pooled(1.0 / np.maximum(a, EPS), 1.0 / np.maximum(b, EPS)),
        "sky_flip_fraction": float(np.mean((inv <= 0) != (inv_ref <= 0))),
        "bitwise_equal": bool(np.array_equal(inv, inv_ref)),
    }
    if f_px is not None and f_ref is not None:
        out["focal_rel_diff"] = float(abs(f_px - f_ref) / f_ref)
    return out


def focal_error(f_pred: float, f_gt: float) -> float:
    return float(abs(f_pred - f_gt) / f_gt)


# ---------------------------------------------------------------- temporal


def warp_backward(x: np.ndarray, flow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``x`` (frame i+1) at p + flow(p) for every pixel p of frame i (bilinear). Returns values and in-bounds mask."""
    h, w = x.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    u = xx + flow[..., 0]
    v = yy + flow[..., 1]
    inb = (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    u0 = np.clip(np.floor(u).astype(int), 0, w - 2)
    v0 = np.clip(np.floor(v).astype(int), 0, h - 2)
    du, dv = np.clip(u - u0, 0, 1), np.clip(v - v0, 0, 1)
    val = (x[v0, u0] * (1 - du) * (1 - dv) + x[v0, u0 + 1] * du * (1 - dv)
           + x[v0 + 1, u0] * (1 - du) * dv + x[v0 + 1, u0 + 1] * du * dv)
    return val, inb


def jitter_pairs(log_res: list[np.ndarray], flows: list[np.ndarray], masks: list[np.ndarray]) -> tuple[float, int]:
    """Mean |e(i+1)(p + flow) - e(i)(p)| over consecutive frames, where e = log pred - log GT (after one affine fit per
    video), on unoccluded valid pixels. The frame-pair form of the paper's track jitter (Eq. F.1)."""
    total, count = 0.0, 0
    for i in range(len(log_res) - 1):
        nxt, inb = warp_backward(log_res[i + 1], flows[i])
        m = masks[i] & inb & np.isfinite(nxt) & np.isfinite(log_res[i])
        total += float(np.abs(nxt[m] - log_res[i][m]).sum())
        count += int(m.sum())
    return (total / max(count, 1)), count


def flow_warped_error(depths: list[np.ndarray], flows: list[np.ndarray], masks: list[np.ndarray]) -> float:
    """GT-free temporal error: mean |log d(i+1)(p + flow) - log d(i)(p)| on unoccluded pixels (flow from GT or RAFT).
    Includes true depth change from motion; use for comparing variants on the same clip, not in absolute terms."""
    logs = [np.log(np.maximum(d, EPS)) for d in depths]
    return jitter_pairs(logs, flows, masks)[0]


def static_flicker(depths: np.ndarray, static_mask: np.ndarray) -> dict[str, float]:
    """Fixed-camera clip: per-pixel temporal std of log depth over ``static_mask``, median and p90 over pixels, and
    the mean absolute frame-to-frame change."""
    logd = np.log(np.maximum(depths.astype(np.float64), EPS))[:, static_mask]
    std = logd.std(axis=0)
    step = np.abs(np.diff(logd, axis=0)).mean()
    return {"flicker_std_median": float(np.median(std)), "flicker_std_p90": float(np.percentile(std, 90)),
            "flicker_step_mean": float(step)}
