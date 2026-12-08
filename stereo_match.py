"""左右目 Marker 立体匹配。

优先用网格/行对齐（适合近平行双目），
极线 F 仅作软约束——装机后空气标定的 F 往往不够准。
"""

from __future__ import annotations

import numpy as np


def _empty():
    empty = np.zeros((0, 2), np.float32)
    return empty, empty, np.zeros((0,), np.float32)


def _median_nn_spacing(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 40.0
    d = pts[:, None, :] - pts[None, :, :]
    dist = np.sqrt((d ** 2).sum(axis=2))
    np.fill_diagonal(dist, np.inf)
    return float(np.median(dist.min(axis=1)))


def _epi_distances(pl: np.ndarray, pr: np.ndarray, F: np.ndarray) -> np.ndarray:
    """返回 (n_l, n_r) 对称极线距离均值。"""
    n_l, n_r = len(pl), len(pr)
    pl_h = np.hstack([pl, np.ones((n_l, 1))])
    pr_h = np.hstack([pr, np.ones((n_r, 1))])
    # 右图极线: L_r = F @ p_l  => 对所有左点一次算完
    lines_r = (F @ pl_h.T).T  # (n_l, 3)
    lines_l = (F.T @ pr_h.T).T  # (n_r, 3)

    # dist_r[i,j] = |a_i x_j + b_i y_j + c_i| / hypot(a,b)
    a, b, c = lines_r[:, 0:1], lines_r[:, 1:2], lines_r[:, 2:3]
    denom_r = np.hypot(a, b) + 1e-12
    dist_r = np.abs(a * pr[:, 0] + b * pr[:, 1] + c) / denom_r

    al, bl, cl = lines_l[:, 0:1], lines_l[:, 1:2], lines_l[:, 2:3]
    denom_l = np.hypot(al, bl) + 1e-12
    # dist_l[j,i] then transpose -> [i,j]
    dist_l = (np.abs(al * pl[:, 0] + bl * pl[:, 1] + cl) / denom_l).T

    return 0.5 * (dist_r + dist_l)


def match_markers(
    pts_l: np.ndarray,
    pts_r: np.ndarray,
    F: np.ndarray | None = None,
    epi_thresh_px: float = 25.0,
    y_tol_ratio: float = 0.45,
    use_epipolar: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    网格友好的立体匹配。

    代价 = |Δy| + w * |Δx - 中位视差|  [+ 软极线项]
    再用互近邻一对一分配。

    参数:
      epi_thresh_px: 最终接受的总代价上限（像素量级）
      y_tol_ratio: 允许的 |Δy| / 点间距 比例
      use_epipolar: 若有 F，是否加入软极线项（装机后 F 不准时可关）
    """
    if pts_l is None or pts_r is None or len(pts_l) == 0 or len(pts_r) == 0:
        return _empty()

    pl = np.asarray(pts_l, dtype=np.float64)
    pr = np.asarray(pts_r, dtype=np.float64)
    n_l, n_r = len(pl), len(pr)

    spacing = _median_nn_spacing(pl)
    y_tol = max(8.0, spacing * y_tol_ratio)

    dy = np.abs(pl[:, 1:2] - pr[:, 1])  # (n_l, n_r)
    dx = pl[:, 0:1] - pr[:, 0]  # 视差 ≈ x_left - x_right

    # 粗筛选估计中位视差
    rough = (dy < y_tol) & (dx > -0.5 * spacing) & (dx < 3.0 * spacing)
    if np.any(rough):
        median_disp = float(np.median(dx[rough]))
    else:
        median_disp = float(np.median(dx)) if n_l and n_r else 0.0

    cost = dy + 0.35 * np.abs(dx - median_disp)
    cost = np.where(dy > y_tol, np.inf, cost)
    cost = np.where((dx < -spacing) | (dx > 4.0 * spacing), np.inf, cost)

    if use_epipolar and F is not None:
        epi = _epi_distances(pl, pr, np.asarray(F, dtype=np.float64))
        # 软约束：极线差大则加罚，但不单独一票否决（装机后 F 常偏）
        cost = cost + 0.25 * epi

    # 互近邻贪心（按代价从小到大）
    flat = [(cost[i, j], i, j) for i in range(n_l) for j in range(n_r) if np.isfinite(cost[i, j])]
    flat.sort(key=lambda t: t[0])

    used_l: set[int] = set()
    used_r: set[int] = set()
    match_l: list[np.ndarray] = []
    match_r: list[np.ndarray] = []
    costs: list[float] = []

    for c, i, j in flat:
        if c > epi_thresh_px:
            break
        if i in used_l or j in used_r:
            continue
        # 互近邻：i 的最优应接近 j，j 的最优应接近 i
        j_best = int(np.argmin(cost[i]))
        i_best = int(np.argmin(cost[:, j]))
        if j_best != j and cost[i, j] > cost[i, j_best] * 1.15:
            continue
        if i_best != i and cost[i, j] > cost[i_best, j] * 1.15:
            continue
        match_l.append(pl[i])
        match_r.append(pr[j])
        costs.append(float(c))
        used_l.add(i)
        used_r.add(j)

    if not match_l:
        return _empty()

    return (
        np.asarray(match_l, dtype=np.float32),
        np.asarray(match_r, dtype=np.float32),
        np.asarray(costs, dtype=np.float32),
    )


def draw_matches(
    left: np.ndarray,
    right: np.ndarray,
    matched_l: np.ndarray,
    matched_r: np.ndarray,
) -> np.ndarray:
    """左右拼接并画匹配线。"""
    import cv2

    h = max(left.shape[0], right.shape[0])
    if left.shape[0] != h:
        left = cv2.resize(left, (int(left.shape[1] * h / left.shape[0]), h))
    if right.shape[0] != h:
        right = cv2.resize(right, (int(right.shape[1] * h / right.shape[0]), h))
    canvas = np.hstack([left, right])
    offset = left.shape[1]
    rng = np.random.default_rng(0)
    for (xl, yl), (xr, yr) in zip(matched_l, matched_r):
        color = tuple(int(c) for c in rng.integers(60, 255, size=3))
        p1 = (int(xl), int(yl))
        p2 = (int(xr) + offset, int(yr))
        cv2.circle(canvas, p1, 4, color, -1)
        cv2.circle(canvas, p2, 4, color, -1)
        cv2.line(canvas, p1, p2, color, 1)
    cv2.putText(
        canvas, f"matches={len(matched_l)}",
        (12, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2,
    )
    return canvas
