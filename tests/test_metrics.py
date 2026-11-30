import numpy as np

from shallowend import metrics, stats
from tests.third_party.depthpro_boundary_metrics import SI_boundary_F1


def _scene(seed: int, h: int = 64, w: int = 96) -> np.ndarray:
    """Piecewise-planar depth with sharp occlusion edges, plus mild noise."""
    rng = np.random.default_rng(seed)
    d = np.full((h, w), 10.0) + rng.normal(0, 0.01, (h, w))
    for _ in range(4):
        y0, x0 = rng.integers(0, h - 10), rng.integers(0, w - 10)
        d[y0 : y0 + rng.integers(5, 30), x0 : x0 + rng.integers(5, 40)] = rng.uniform(1, 8)
    return d


def test_boundary_f1_matches_depth_pro():
    for seed in range(20):
        gt = _scene(seed)
        pred = gt * np.exp(np.random.default_rng(100 + seed).normal(0, 0.05, gt.shape))
        assert np.isclose(metrics.si_boundary_f1(pred, gt), SI_boundary_F1(pred, gt), atol=1e-12)
    gt = _scene(1)
    assert np.isclose(metrics.si_boundary_f1(gt, gt), 1.0)


def test_fidelity_identity_and_scale():
    inv = 1.0 / _scene(3)
    f = metrics.fidelity(inv, inv)
    assert f["bitwise_equal"] and f["absrel_inv"] == 0 and f["delta_1.01"] == 1.0
    g = metrics.fidelity(inv * 1.02, inv)
    assert np.isclose(g["absrel_inv"], 0.02) and g["delta_1.01"] == 0.0 and g["delta_1.05"] == 1.0
    # a 2% longer focal moves metric depth by 2% even when the network output is identical
    h = metrics.fidelity(inv, inv, f_px=102.0, f_ref=100.0)
    assert np.isclose(h["absrel_inv"], 1 - 1 / 1.02) and np.isclose(h["focal_rel_diff"], 0.02)  # in inverse depth


def test_gt_metrics_and_alignment():
    gt = _scene(5)
    valid = np.ones_like(gt, dtype=bool)
    m = metrics.gt_metrics(gt * 1.1, gt, valid)
    assert np.isclose(m["abs_rel"], 0.1) and m["delta1"] == 1.0
    inv_pred = 0.5 / gt + 0.01  # affine in inverse depth -> perfectly aligned
    a = metrics.aligned_metrics(inv_pred, gt, valid)
    assert a["affine_abs_rel"] < 1e-9 and np.isclose(a["affine_scale"], 2.0)


def test_paired_bootstrap_and_verdict():
    rng = np.random.default_rng(0)
    b = rng.normal(0.1, 0.02, 200)
    d = stats.paired_diff(b + 0.01, b)
    assert d["excludes_zero"] and np.isclose(d["mean"], 0.01)
    assert stats.verdict(d, floor=0.02, higher_is_better=False) == "not distinguishable (inside floor)"
    assert stats.verdict(d, floor=0.001, higher_is_better=False) == "worse"


def test_jitter_zero_for_consistent_video():
    gt = _scene(7)
    res = [np.zeros_like(gt) + 0.3 for _ in range(3)]  # constant log residual -> no jitter
    flows = [np.zeros(gt.shape + (2,)) for _ in range(2)]
    masks = [np.ones_like(gt, dtype=bool) for _ in range(2)]
    j, n = metrics.jitter_pairs(res, flows, masks)
    assert j == 0 and n > 0


def test_edge_f1_pooled_is_one_for_identical_and_drops_with_noise():
    d = _scene(11)
    assert metrics.edge_f1_pooled(d, d) == 1.0
    assert metrics.si_boundary_f1(d, d) <= 1.0  # the paper metric need not reach 1 for identical maps
    noisy = d * np.exp(np.random.default_rng(1).normal(0, 0.05, d.shape))
    assert metrics.edge_f1_pooled(noisy, d) < 1.0
    assert metrics.fidelity(1 / d, 1 / d)["edge_f1_vs_ref"] == 1.0


def test_scrub_keeps_json_escapes():
    import json

    from shallowend.provenance import scrub

    s = json.dumps({"stdout": "Wrote /var/folders/lc/abc/T/tmp1/x.png, /var/folders/lc/abc/T/tmp1/x.npz.\nFocal length: 1566.8 px"})
    out = json.loads(scrub(s))["stdout"]
    assert out == "Wrote <tmp>, <tmp>\nFocal length: 1566.8 px"
    assert json.loads(scrub(json.dumps({"p": "/Users/someone/shallowend/x"})))["p"] == "~/shallowend/x"


def test_gt_metrics_caps_sky_at_max_depth():
    gt = np.full((4, 4), 70.0)
    valid = np.ones_like(gt, dtype=bool)
    pred = gt.copy()
    pred[0, 0] = np.inf  # sky predicted on a 70 m LiDAR point
    m = metrics.gt_metrics(pred, gt, valid, max_depth=80.0)
    assert np.isclose(m["rmse"], np.sqrt(10.0**2 / 16)) and m["delta1"] == 1.0  # 80 vs 70 is within 1.25
