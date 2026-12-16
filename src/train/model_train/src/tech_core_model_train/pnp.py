"""@brief 下标对齐的参考 PnP。"""

from dataclasses import dataclass, field
from threading import Lock

import cv2
import numpy as np
from tech_core_data_generator.geometry import geometry_contract

_RANSAC_LOCK = Lock()


@dataclass(frozen=True)
class KeypointModel:
    """@brief 来自数据集几何契约的有序核心系关键点。"""

    points: np.ndarray = field(
        default_factory=lambda: np.array(geometry_contract()["points_m"])
    )  ##< 核心系 XYZ，单位 m。


def _spans_plane(singular):
    """@brief 用第二奇异值相对主方向的大小判断点集是否至少张成二维。"""
    return singular[0] > 1e-12 and singular[1] > singular[0] * 1e-7


def _singular_values(points):
    """@brief 返回去中心化坐标的奇异值。"""
    return np.linalg.svd(points - points.mean(axis=0), compute_uv=False)


def _collapsed_image_points(error):
    """@brief 识别 SQPnP 在直接拟合和 RANSAC 重拟合中对图像点方差的断言。"""
    return error.func == "computeOmega" and error.err == "point_coordinate_variance >= POINT_VARIANCE_THRESHOLD"


def estimate(model, pixels, valid, camera_matrix, distortion=None):
    """@brief 估计核心系在相机光学系中的位姿，使用参考实现的 3 pixel 一致性半径。

    @param[in] model 有序的核心系几何，单位 m。
    @param[in] pixels 下标对齐的原图观测，单位 pixel。
    @param[in] valid 经置信度与图像边界过滤后的逐点掩码，缺失点须标为无效。
    @param[in] camera_matrix 原始针孔相机内参，单位 pixel。
    @param[in] distortion 标准 OpenCV 畸变参数；针孔相机为 None。
    @return 齐次 camera_from_core（平移单位 m），不可解帧返回 None。解算要求至少 4 个非共线内点。
    @throws cv2.error 相机标定格式不符合 OpenCV 的要求。
    """
    pixels = np.asarray(pixels, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    obj, img = model.points[valid], pixels[valid]
    if len(obj) < 4:
        return None
    camera = np.asarray(camera_matrix, dtype=np.float64)
    dist = None if distortion is None else np.asarray(distortion, dtype=np.float64)
    robust = len(obj) >= 5
    ranks = {}
    seeds = _hypotheses(obj, img, camera, dist, ranks)

    def noncollinear(indices):
        """@brief 仅为本帧首次出现的支持集计算模型点和图像点的秩。"""
        key = tuple(indices)
        if key not in ranks:
            ranks[key] = _spans_plane(_singular_values(obj[indices])) and _spans_plane(_singular_values(img[indices]))
        return ranks[key]

    threshold = 3.0
    best = None
    for rvec, tvec, support in seeds:
        if not _positive_depth(obj, rvec, tvec):
            continue
        for _ in range(4):
            rvec, tvec = cv2.solvePnPRefineLM(
                obj[support],
                img[support],
                camera,
                dist,
                rvec.copy(),
                tvec.copy(),
                criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 50, 1e-10),
            )
            if not _positive_depth(obj, rvec, tvec):
                break
            residual = _residuals(obj, img, camera, dist, rvec, tvec)
            inliers = np.flatnonzero(residual <= threshold)
            if len(inliers) < 4 or not noncollinear(inliers):
                break
            # 在同一组观测上为每个种子打分，离群点按截断代价计入。
            score = float(np.sum(np.minimum(residual**2, threshold**2) if robust else residual**2))
            if np.isfinite(score) and (best is None or score < best[0]):
                best = score, rvec.copy(), tvec.copy(), residual
            if np.array_equal(support, inliers):
                break
            support = inliers
    if best is None:
        return None
    _, rvec, tvec, residual = best
    if robust:
        rvec, tvec = _refine_huber(obj, img, camera, dist, rvec, tvec, residual, noncollinear)
    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(rvec)[0]
    transform[:3, 3] = np.asarray(tvec).reshape(3)
    return transform


def _hypotheses(obj, img, camera, dist, ranks):
    """@brief 生成有序的初始位姿并记录每个候选支持集的秩检验结果。"""
    centered = obj - obj.mean(axis=0)
    _, singular, basis = np.linalg.svd(centered, full_matrices=False)
    if not _spans_plane(singular) or not _spans_plane(_singular_values(img)):
        return []
    planar = singular[-1] <= singular[0] * 1e-7
    full = np.arange(len(obj))
    groups = {tuple(full): full}
    ranks[tuple(full)] = True
    seeds = []
    if len(obj) >= 5:
        if planar:
            plane = np.ascontiguousarray(centered @ basis[:2].T)
            undistorted = cv2.undistortPoints(img.reshape(-1, 1, 2), camera, dist, P=camera).reshape(-1, 2)
            with _RANSAC_LOCK:
                cv2.setRNGSeed(0)
                homography, mask = cv2.findHomography(
                    plane, undistorted, cv2.RANSAC, 3.0, maxIters=300, confidence=0.999
                )
            if homography is not None and np.isfinite(homography).all():
                selected = np.flatnonzero(mask)
                if len(selected) >= 4:
                    groups[tuple(selected)] = selected
        methods = (cv2.SOLVEPNP_AP3P,) if planar else (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_AP3P)
        for method in methods:
            try:
                with _RANSAC_LOCK:
                    cv2.setRNGSeed(0)
                    ok, rvec, tvec, mask = cv2.solvePnPRansac(
                        obj,
                        img,
                        camera,
                        dist,
                        iterationsCount=300,
                        reprojectionError=3.0,
                        confidence=0.999,
                        flags=method,
                    )
            except cv2.error as error:
                if not _collapsed_image_points(error):
                    raise
                continue
            if ok:
                selected = np.sort(mask.ravel())
                groups[tuple(selected)] = selected
                seeds.append((rvec, tvec, selected))
        if len(obj) <= 6:
            for excluded in full:
                selected = np.delete(full, excluded)
                groups[tuple(selected)] = selected

    for key, indices in groups.items():
        solve_obj, solve_img = obj[indices], img[indices]
        group_planar = planar
        if len(indices) < len(obj):
            values = _singular_values(solve_obj)
            ranks[key] = _spans_plane(values) and _spans_plane(_singular_values(solve_img))
            if not ranks[key]:
                continue
            group_planar = values[-1] <= values[0] * 1e-7
        methods = (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_IPPE) if group_planar else (cv2.SOLVEPNP_SQPNP,)
        for method in methods:
            try:
                _, rotations, translations, *_ = cv2.solvePnPGeneric(solve_obj, solve_img, camera, dist, flags=method)
            except cv2.error as error:
                if not _collapsed_image_points(error):
                    raise
                continue
            seeds.extend((r, t, indices) for r, t in zip(rotations, translations, strict=True))
    return seeds


def _refine_huber(obj, img, camera, dist, rvec, tvec, residual, noncollinear):
    """@brief 在邻近观测上做 Huber 加权的局部位姿细化。"""
    threshold = 3.0
    active = np.flatnonzero(residual <= 2 * threshold)
    original = (rvec, tvec)
    if not noncollinear(active):
        return original
    parameters = np.r_[rvec.reshape(3), tvec.reshape(3)]

    def _objective(value):
        """@brief 计算像素域 Huber 目标函数及位姿的解析雅可比。"""
        projection, jacobian = cv2.projectPoints(obj[active], value[:3], value[3:], camera, dist)
        residual_xy = projection.reshape(-1, 2) - img[active]
        norm = np.linalg.norm(residual_xy, axis=1)
        loss = np.where(norm <= threshold, norm**2, 2 * threshold * norm - threshold**2)
        return float(np.sum(loss)), residual_xy, jacobian[:, :6], norm

    # 邻近观测获得连续权重，远处离群点仍被排除。
    # 使用 OpenCV 解析雅可比，避免额外引入 SciPy 运行时依赖。
    for _ in range(8):
        cost, residual_xy, jacobian, norm = _objective(parameters)
        weights = np.repeat(threshold / np.maximum(norm, threshold), 2)
        normal = jacobian.T @ (weights[:, None] * jacobian)
        gradient = jacobian.T @ (weights * residual_xy.ravel())
        damping = 1e-6 * np.diag(np.maximum(np.diag(normal), 1.0))
        step = np.linalg.lstsq(normal + damping, gradient, rcond=None)[0]
        accepted = False
        for scale in (1.0, 0.5, 0.25, 0.125):
            proposal = parameters - scale * step
            if _positive_depth(obj, proposal[:3], proposal[3:]) and _objective(proposal)[0] < cost:
                parameters, accepted = proposal, True
                break
        if not accepted:
            break
    rotation, translation = parameters[:3].reshape(3, 1), parameters[3:].reshape(3, 1)
    residual = _residuals(obj, img, camera, dist, rotation, translation)
    final_inliers = np.flatnonzero(residual <= threshold)
    if len(final_inliers) < 4 or not noncollinear(final_inliers):
        return original
    return rotation, translation


def _positive_depth(obj: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> bool:
    """@brief 对参与拟合位姿的每个观测做正深度（cheirality）检验。"""
    if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
        return False
    depth = (obj @ cv2.Rodrigues(rvec)[0].T + np.asarray(tvec).reshape(1, 3))[:, 2]
    return bool(np.all(depth > 1e-9))


def _residuals(
    obj: np.ndarray, img: np.ndarray, camera: np.ndarray, dist: np.ndarray, rvec: np.ndarray, tvec: np.ndarray
) -> np.ndarray:
    """@brief 返回原图像素下的欧氏重投影残差。"""
    projected = cv2.projectPoints(obj, rvec, tvec, camera, dist)[0].reshape(-1, 2)
    return np.linalg.norm(projected - img, axis=1)
