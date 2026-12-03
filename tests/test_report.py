"""Checks for the crack report and the texture-aware crack detector."""

import numpy as np

from physistruct.metrics import local_background, segment_cracks
from physistruct.report import crack_report, skeleton_length


def test_skeleton_length_straight_and_diagonal():
    a = np.zeros((64, 64), bool)
    a[30, 5:45] = True
    assert skeleton_length(a) == 39.0
    b = np.zeros((64, 64), bool)
    for i in range(5, 45):
        b[i, i] = True
    assert abs(skeleton_length(b) - 39 * np.sqrt(2)) < 1e-6


def test_crack_report_counts_and_measures():
    m = np.zeros((256, 256), bool)
    m[100:102, 40:120] = True                    # 2 px wide, 80 px long, horizontal
    m[180, 150:200] = True                       # 1 px wide, 50 px long
    r = crack_report(m, field_of_view_mm=25.6)   # 0.1 mm per pixel
    assert r["n_cracks"] == 2
    first = r["cracks"][0]
    assert abs(first["length_mm"] - 7.9) < 0.3 and abs(first["width_mm"] - 0.2) < 0.03
    assert first["angle_deg"] in (0.0, 180.0)


def test_local_background_is_global_value_without_texture():
    mu = np.ones((128, 128), np.float32)
    region = np.ones_like(mu, bool)
    mu[60:62, 20:100] = 0.2                      # a crack
    bg = local_background(mu, region, 1.0, 0.9, 6.0)
    assert np.allclose(bg, 1.0, atol=1e-4)       # the crack does not pull its own reference down
    assert segment_cracks(mu, region, 1.0, 0.9, 5, local_sigma=6.0).sum() == 160


def test_local_detector_ignores_smooth_texture():
    y, x = np.mgrid[0:128, 0:128]
    mu = (1.0 + 0.15 * np.sin(x / 10.0)).astype(np.float32)   # strong smooth texture, no crack
    region = np.ones_like(mu, bool)
    assert segment_cracks(mu, region, 1.0, 0.9, 5).sum() > 0                    # global: false alarms
    assert segment_cracks(mu, region, 1.0, 0.9, 5, local_sigma=6.0).sum() == 0  # texture-aware: none
