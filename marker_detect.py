"""中空指尖柔性材料背面白色圆点 Marker 检测与网格估计。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class MarkerParams:
    """检测参数，可在预览窗口用按键微调。默认值来自 config.py。"""

    dark_markers: bool = True
    blur_ksize: int = 5
    threshold: int = 0  # 0=自适应，>0 为固定阈值
    block_size: int = 155
    C: int = 3
    min_area: int = 410
    max_area: int = 2500
    min_circularity: float = 0.45
    grid_tol: float = 0.35

    @classmethod
    def from_config(cls) -> "MarkerParams":
        try:
            import config as cfg
            return cls(
                dark_markers=getattr(cfg, "MARKER_DARK", True),
                block_size=getattr(cfg, "MARKER_BLOCK_SIZE", 155),
                C=getattr(cfg, "MARKER_C", 3),
                min_area=getattr(cfg, "MARKER_MIN_AREA", 410),
                max_area=getattr(cfg, "MARKER_MAX_AREA", 2500),
                min_circularity=getattr(cfg, "MARKER_MIN_CIRCULARITY", 0.45),
            )
        except ImportError:
            return cls()


@dataclass
class MarkerResult:
    centers: np.ndarray  # (N, 2) float32, (x, y)
    radii: np.ndarray  # (N,)
    count: int
    rows: int
    cols: int
    spacing_px: float  # 估计的网格间距
    binary: np.ndarray  # 调试用二值图


def _odd(n: int) -> int:
    n = max(3, int(n))
    return n if n % 2 == 1 else n + 1


def detect_markers(image: np.ndarray, params: MarkerParams | None = None) -> MarkerResult:
    """从 BGR/灰度图中检测圆形 Marker。"""
    params = params or MarkerParams()

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    k = _odd(params.blur_ksize)
    blur = cv2.GaussianBlur(gray, (k, k), 0)

    if params.threshold > 0:
        _, binary = cv2.threshold(blur, params.threshold, 255, cv2.THRESH_BINARY)
    else:
        bs = _odd(params.block_size)
        binary = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, bs, params.C,
        )

    # 暗色 marker：反相后白点更易找轮廓
    if params.dark_markers:
        binary = cv2.bitwise_not(binary)

    # 去噪
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    centers: list[list[float]] = []
    radii: list[float] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < params.min_area or area > params.max_area:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri < 1e-3:
            continue
        circularity = 4.0 * np.pi * area / (peri * peri)
        if circularity < params.min_circularity:
            continue
        (x, y), r = cv2.minEnclosingCircle(cnt)
        centers.append([x, y])
        radii.append(r)

    if not centers:
        return MarkerResult(
            centers=np.zeros((0, 2), np.float32),
            radii=np.zeros((0,), np.float32),
            count=0, rows=0, cols=0, spacing_px=0.0, binary=binary,
        )

    pts = np.asarray(centers, dtype=np.float32)
    rad = np.asarray(radii, dtype=np.float32)
    rows, cols, spacing = estimate_grid(pts, params.grid_tol)

    return MarkerResult(
        centers=pts, radii=rad, count=len(pts),
        rows=rows, cols=cols, spacing_px=spacing, binary=binary,
    )


def estimate_grid(pts: np.ndarray, tol: float = 0.35) -> tuple[int, int, float]:
    """
    用最近邻间距估计网格行列数。
    返回 (rows, cols, spacing_px)；点太少时返回 (0, 0, 0)。
    """
    n = len(pts)
    if n < 4:
        return 0, 0, 0.0

    # 每个点到最近邻的距离
    diffs = pts[:, None, :] - pts[None, :, :]
    dist = np.sqrt((diffs ** 2).sum(axis=2))
    np.fill_diagonal(dist, np.inf)
    nn = dist.min(axis=1)
    spacing = float(np.median(nn))
    if spacing < 1e-3:
        return 0, 0, 0.0

    # 按 y 聚类成行，按 x 聚类成列
    ys = np.sort(pts[:, 1])
    xs = np.sort(pts[:, 0])

    def cluster_1d(values: np.ndarray, gap: float) -> int:
        if len(values) == 0:
            return 0
        groups = 1
        last = values[0]
        for v in values[1:]:
            if v - last > gap:
                groups += 1
            last = v
        return groups

    # 行/列间距约等于 spacing；用 0.6*spacing 作为分簇间隙
    gap = spacing * 0.6
    rows = cluster_1d(ys, gap)
    cols = cluster_1d(xs, gap)

    # 合理性检查：rows*cols 应接近点数
    if rows > 0 and cols > 0:
        expected = rows * cols
        if abs(expected - n) > max(3, int(0.25 * n)):
            # 退化：用开方粗估
            side = int(round(np.sqrt(n)))
            rows, cols = side, int(round(n / max(side, 1)))

    return int(rows), int(cols), spacing


def draw_markers(
    image: np.ndarray,
    result: MarkerResult,
    label: str = "",
    show_index: bool = False,
) -> np.ndarray:
    """在图像上画出检测结果。"""
    vis = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    for i, ((x, y), r) in enumerate(zip(result.centers, result.radii)):
        cv2.circle(vis, (int(x), int(y)), int(max(2, r)), (0, 255, 0), 1)
        cv2.circle(vis, (int(x), int(y)), 2, (0, 0, 255), -1)
        if show_index:
            cv2.putText(
                vis, str(i), (int(x) + 3, int(y) - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 200, 0), 1,
            )

    # FOV 覆盖提示：检测点包围盒相对图像面积
    h, w = vis.shape[:2]
    coverage = 0.0
    if result.count >= 3:
        x0, y0 = result.centers.min(axis=0)
        x1, y1 = result.centers.max(axis=0)
        coverage = float((x1 - x0) * (y1 - y0) / (w * h + 1e-6))
        cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), (255, 128, 0), 1)

    grid_txt = f"{result.cols}x{result.rows}" if result.rows and result.cols else "?"
    lines = [
        f"{label} count={result.count}  grid~{grid_txt}  spacing={result.spacing_px:.1f}px",
        f"bbox_coverage={coverage * 100:.0f}%  (目标:尽量铺满有效传感区)",
    ]
    y = 28
    for t in lines:
        cv2.putText(vis, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        y += 28
    return vis
