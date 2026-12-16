"""LiteHRNet 热图与网络输出契约。"""

import numpy as np
import pytest
import torch

from tech_core_model_train.litehrnet.model import LiteKeypoints, decode_heatmaps, heatmap_targets


def test_subpixel_heatmaps():
    """@brief 高斯目标能还原裁剪图中的小数像素坐标，缺失点对应全零热图。"""
    points = np.array([[32.25, 140.7], [0.0, 0.0], [np.nan, np.nan]])
    maps = heatmap_targets(points, [True, True, False])
    xy, peaks = decode_heatmaps(maps)
    np.testing.assert_allclose(xy[:2], points[:2], atol=0.01)
    np.testing.assert_allclose(peaks[0], np.exp(-((0.25 / 2) ** 2 + (0.7 / 2) ** 2) / (2 * 2.5**2)))
    assert peaks[2] == 0


@pytest.mark.parametrize("variant", [18, 30])
def test_output_shapes(variant):
    """@brief 两个 HKUST 变体都输出规范的 16 张热图与图像内 logit。"""
    torch.set_num_threads(2)
    with torch.no_grad():
        maps, logits = LiteKeypoints(variant).eval()(torch.zeros(1, 3, 256, 256))
    assert maps.shape == (1, 16, 128, 128) and logits.shape == (1, 16)
