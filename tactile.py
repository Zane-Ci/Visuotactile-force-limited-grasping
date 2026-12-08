"""
双材料中空指尖视触觉处理管线。

流程: 检测白色 Marker → 立体匹配 → 空气三角测量 → 相对参考帧计算压痕/形变。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import config
from marker_detect import MarkerParams, detect_markers
from stereo_match import match_markers
from triangulate import filter_valid_depth, triangulate_points


@dataclass
class StereoCalib:
    """从 stereo_calibration.npz 加载的双目标定。"""

    K_l: np.ndarray
    K_r: np.ndarray
    R_l2r: np.ndarray
    T_l2r: np.ndarray
    F: np.ndarray | None = None

    @classmethod
    def load(cls, path: str | None = None) -> "StereoCalib":
        path = path or config.CALIBRATION_OUTPUT
        data = np.load(path)
        return cls(
            K_l=data["K_left"],
            K_r=data["K_right"],
            R_l2r=data["R_left_to_right"],
            T_l2r=data["T_left_to_right"],
            F=data["F"] if "F" in data.files else None,
        )


@dataclass
class TactileReference:
    """无接触参考帧：左目像素坐标 + 3D 位置。"""

    pixels: np.ndarray   # (N, 2)
    points3d: np.ndarray  # (N, 3)

    @classmethod
    def empty(cls) -> "TactileReference":
        return cls(
            pixels=np.zeros((0, 2), np.float32),
            points3d=np.zeros((0, 3), np.float64),
        )

    def valid(self) -> bool:
        return len(self.pixels) >= 4

    @property
    def z_ref(self) -> np.ndarray:
        return self.points3d[:, 2]


@dataclass
class TactileResult:
    """单帧处理结果。"""

    matched_l: np.ndarray
    matched_r: np.ndarray
    points3d: np.ndarray       # (M, 3)
    valid_mask: np.ndarray     # (M,) 深度有效
    left_count: int
    right_count: int
    left_markers: object | None = None
    right_markers: object | None = None


def process_frame(
    left: np.ndarray,
    right: np.ndarray,
    calib: StereoCalib,
    marker_params: MarkerParams | None = None,
    z_min: float | None = None,
    z_max: float | None = None,
) -> TactileResult:
    """检测、匹配、三角测量一帧。"""
    params = marker_params or MarkerParams.from_config()
    z_min = z_min if z_min is not None else getattr(config, "DEPTH_Z_MIN_MM", 5.0)
    z_max = z_max if z_max is not None else getattr(config, "DEPTH_Z_MAX_MM", 200.0)

    rl = detect_markers(left, params)
    rr = detect_markers(right, params)

    use_epi = bool(getattr(config, "STEREO_MATCH_USE_EPIPOLAR", False))
    ml, mr, _ = match_markers(
        rl.centers, rr.centers,
        F=calib.F if use_epi else None,
        epi_thresh_px=config.STEREO_MATCH_EPI_THRESH_PX,
        y_tol_ratio=getattr(config, "STEREO_MATCH_Y_TOL_RATIO", 0.45),
        use_epipolar=use_epi,
    )

    if len(ml) == 0:
        return TactileResult(
            matched_l=ml, matched_r=mr,
            points3d=np.zeros((0, 3), np.float64),
            valid_mask=np.zeros((0,), dtype=bool),
            left_count=rl.count, right_count=rr.count,
            left_markers=rl, right_markers=rr,
        )

    pts3d = triangulate_points(ml, mr, calib.K_l, calib.K_r, calib.R_l2r, calib.T_l2r)
    valid = filter_valid_depth(pts3d, z_min, z_max)

    return TactileResult(
        matched_l=ml, matched_r=mr,
        points3d=pts3d, valid_mask=valid,
        left_count=rl.count, right_count=rr.count,
        left_markers=rl, right_markers=rr,
    )


def capture_reference(result: TactileResult) -> TactileReference:
    """从当前帧有效匹配点建立参考。"""
    valid = result.valid_mask
    return TactileReference(
        pixels=result.matched_l[valid].copy(),
        points3d=result.points3d[valid].copy(),
    )


def nn_spacing(points: np.ndarray) -> float:
    if len(points) < 2:
        return 40.0
    diff = points[:, None, :] - points[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    np.fill_diagonal(dist, np.inf)
    return float(np.median(dist.min(axis=1)))


def associate_to_reference(
    pixels: np.ndarray,
    ref: TactileReference,
    max_dist_px: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    将当前帧匹配点关联到参考帧最近邻。

    返回:
      ref_idx: (M,) 每个当前点对应的参考点索引，-1 表示无匹配
      dist_px: (M,) 像素距离
    """
    n = len(pixels)
    ref_idx = np.full(n, -1, dtype=np.int32)
    dist_px = np.full(n, np.inf, dtype=np.float64)
    if not ref.valid() or n == 0:
        return ref_idx, dist_px

    if max_dist_px is None:
        max_dist_px = nn_spacing(ref.pixels) * 0.55

    for i, p in enumerate(pixels):
        d = np.linalg.norm(ref.pixels - p, axis=1)
        j = int(np.argmin(d))
        if d[j] <= max_dist_px:
            ref_idx[i] = j
            dist_px[i] = float(d[j])
    return ref_idx, dist_px


def compute_indentation(
    result: TactileResult,
    ref: TactileReference,
    max_dist_px: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    计算压痕深度 Δz = Z_ref - Z_cur（正值表示向相机方向凹陷）。

    返回:
      delta_z: (M,) mm
      valid: (M,) 是否有效关联且深度有效
    """
    n = len(result.matched_l)
    delta_z = np.zeros(n, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    if not ref.valid() or n == 0:
        return delta_z, valid

    ref_idx, _ = associate_to_reference(result.matched_l, ref, max_dist_px)
    for i in range(n):
        if ref_idx[i] < 0 or not result.valid_mask[i]:
            continue
        z_ref = ref.points3d[ref_idx[i], 2]
        z_cur = result.points3d[i, 2]
        if np.isfinite(z_ref) and np.isfinite(z_cur):
            delta_z[i] = z_ref - z_cur
            valid[i] = True
    return delta_z, valid


def compute_displacement_3d(
    result: TactileResult,
    ref: TactileReference,
    max_dist_px: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    计算 3D 位移向量 P_cur - P_ref。

    返回:
      disp: (M, 3) mm
      valid: (M,)
    """
    n = len(result.matched_l)
    disp = np.zeros((n, 3), dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    if not ref.valid() or n == 0:
        return disp, valid

    ref_idx, _ = associate_to_reference(result.matched_l, ref, max_dist_px)
    for i in range(n):
        j = ref_idx[i]
        if j < 0 or not result.valid_mask[i]:
            continue
        disp[i] = result.points3d[i] - ref.points3d[j]
        valid[i] = True
    return disp, valid


def force_proxy_from_result(
    result: TactileResult,
    ref: TactileReference | None = None,
    z_free_ref: float | None = None,
) -> tuple[float, float, float]:
    """
    计算力反馈代理指标。

    若已有参考帧，用参考帧中位压痕；否则用全局 Z 下沉量。

    返回:
      (force_proxy_mm, mean_indent_mm, max_indent_mm)
    """
    valid_z = result.valid_mask
    if not np.any(valid_z):
        return 0.0, 0.0, 0.0

    if ref is not None and ref.valid():
        delta_z, assoc_valid = compute_indentation(result, ref)
        indents = delta_z[assoc_valid & (delta_z > 0)]
        if len(indents) == 0:
            return 0.0, 0.0, 0.0
        return float(np.median(indents)), float(np.mean(indents)), float(np.max(indents))

    z_cur = float(np.median(result.points3d[valid_z, 2]))
    if z_free_ref is None:
        return 0.0, 0.0, 0.0
    proxy = max(0.0, z_cur - z_free_ref)
    return proxy, proxy, proxy


def depth_to_color(h: float, h_max: float = 3.0) -> tuple[int, int, int]:
    """压痕深度 → BGR 颜色（蓝→绿→红）。"""
    t = float(np.clip(h / h_max, 0.0, 1.0))
    if t < 0.5:
        u = t / 0.5
        return (int(255 * (1 - u)), int(255 * u), 0)
    u = (t - 0.5) / 0.5
    return (0, int(255 * (1 - u)), int(255 * u))
