"""带畸变的平面与空间参考 PnP，含缺失关键点与一个离群点。"""

import cv2
import numpy as np
import pytest

from tech_core_model_train.pnp import KeypointModel, estimate


@pytest.mark.parametrize("planar", [False, True])
def test_consensus_with_distortion(planar):
    """@brief 在一个错配像素与若干掩蔽观测下仍能还原已知核心位姿。"""
    model = KeypointModel()
    camera = np.array([[520.0, 0.0, 319.5], [0.0, 510.0, 239.5], [0.0, 0.0, 1.0]])
    dist = np.array([-0.12, 0.035, 0.001, -0.002, 0.004])
    rotation, translation = np.array([0.2, -1.2, 0.1]), np.array([0.03, -0.02, 0.8])
    pixels = cv2.projectPoints(model.points, rotation, translation, camera, dist)[0].reshape(-1, 2)
    valid = np.ones(16, bool)
    if planar:
        valid = model.points[:, 0] == -0.1
    pixels[7] += [52.0, -40.0]
    pixels[8] = np.nan
    valid[8] = False
    result = estimate(model, pixels, valid, camera, dist)
    np.testing.assert_allclose(result[:3, :3], cv2.Rodrigues(rotation)[0], atol=1e-7)
    np.testing.assert_allclose(result[:3, 3], translation, atol=1e-8)


def test_four_points_with_one_outlier():
    """@brief 四角均在阈值内时可解，一个角错配后失去一致集。"""
    model = KeypointModel()
    camera = np.array([[520.0, 0.0, 319.5], [0.0, 510.0, 239.5], [0.0, 0.0, 1.0]])
    rotation, translation = np.array([0.2, -1.2, 0.1]), np.array([0.0, 0.0, 0.8])
    pixels = cv2.projectPoints(model.points, rotation, translation, camera, None)[0].reshape(-1, 2)
    valid = np.zeros(len(pixels), bool)
    valid[[5, 7, 11, 14]] = True
    assert estimate(model, pixels, valid, camera) is not None
    pixels[14] += [80.0, -60.0]
    assert estimate(model, pixels, valid, camera) is None


def test_too_few_points():
    """@brief 仅三个可用关键点时无法确定参考位姿。"""
    assert estimate(KeypointModel(), np.ones((16, 2)), np.arange(16) < 3, np.eye(3)) is None


def test_collapsed_pixels_keep_other_hypotheses():
    """@brief 图像点聚集导致 SQPnP 退化时仍能用 AP3P 解算。"""
    model = KeypointModel()
    camera = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    pixels = 0.5 * model.points[:, :2] + [320, 240]
    assert estimate(model, pixels, np.ones(16, bool), camera) is not None


def test_invalid_distortion_propagates():
    """@brief 清单中的单元素畸变向量由 OpenCV 报错。"""
    model = KeypointModel()
    camera = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    pixels = cv2.projectPoints(model.points, np.zeros(3), np.array([0.0, 0.0, 1.0]), camera, None)[0]
    with pytest.raises(cv2.error):
        estimate(model, pixels.reshape(-1, 2), np.ones(16, bool), camera, [0.0])
