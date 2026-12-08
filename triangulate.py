"""
双材料中空指尖视触觉：空气中双目三角测量。

相机透过中空腔体直接观测柔性材料背面的白色 Marker，光路为空气，
无需折射校正（RSRT）。

单位：mm，坐标系为左相机坐标系（X 右、Y 下、Z 前）。
"""

from __future__ import annotations

import cv2
import numpy as np


def projection_matrices(
    K_l: np.ndarray,
    K_r: np.ndarray,
    R_l2r: np.ndarray,
    T_l2r: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    构建投影矩阵 P1, P2（OpenCV stereoCalibrate 约定：X_r = R @ X_l + T）。
    """
    R = np.asarray(R_l2r, dtype=np.float64)
    T = np.asarray(T_l2r, dtype=np.float64).reshape(3, 1)
    Kl = np.asarray(K_l, dtype=np.float64)
    Kr = np.asarray(K_r, dtype=np.float64)
    P1 = Kl @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = Kr @ np.hstack([R, T])
    return P1, P2


def triangulate_point(
    pl: np.ndarray,
    pr: np.ndarray,
    K_l: np.ndarray,
    K_r: np.ndarray,
    R_l2r: np.ndarray,
    T_l2r: np.ndarray,
) -> np.ndarray:
    """单点三角测量，返回左相机坐标系下的 3D 点 (x, y, z)。"""
    pts = triangulate_points(
        np.asarray([pl], dtype=np.float64),
        np.asarray([pr], dtype=np.float64),
        K_l, K_r, R_l2r, T_l2r,
    )
    return pts[0]


def triangulate_points(
    pts_l: np.ndarray,
    pts_r: np.ndarray,
    K_l: np.ndarray,
    K_r: np.ndarray,
    R_l2r: np.ndarray,
    T_l2r: np.ndarray,
) -> np.ndarray:
    """
    批量三角测量。

    参数:
      pts_l, pts_r: (N, 2) 像素坐标
    返回:
      (N, 3) 左相机坐标系 3D 点；无效点 z 为 nan
    """
    n = len(pts_l)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64)

    P1, P2 = projection_matrices(K_l, K_r, R_l2r, T_l2r)
    pl = np.asarray(pts_l, dtype=np.float64).T  # 2 x N
    pr = np.asarray(pts_r, dtype=np.float64).T

    homog = cv2.triangulatePoints(P1, P2, pl, pr)
    w = homog[3]
    valid = np.abs(w) > 1e-12
    pts3d = np.full((n, 3), np.nan, dtype=np.float64)
    if np.any(valid):
        pts3d[valid] = (homog[:3, valid] / w[valid]).T
    return pts3d


def filter_valid_depth(
    pts3d: np.ndarray,
    z_min: float = 5.0,
    z_max: float = 200.0,
) -> np.ndarray:
    """返回有效深度点的布尔掩码。"""
    z = pts3d[:, 2]
    return np.isfinite(z) & (z >= z_min) & (z <= z_max)
