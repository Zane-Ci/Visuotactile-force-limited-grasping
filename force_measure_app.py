"""实时法向力测量公共循环（含卸力后自动回零）。"""

from __future__ import annotations

import os
import time
from collections import deque

import cv2
import numpy as np

import config
from force_model import ForceModel, indent_feature_from_deltas
from marker_detect import MarkerParams, draw_markers
from stereo_camera import StereoCamera, make_preview
from tactile import (
    StereoCalib,
    TactileReference,
    capture_reference,
    compute_indentation,
    depth_to_color,
    process_frame,
)


def _wait_ms() -> int:
    fps = float(getattr(config, "PREVIEW_FPS", 4))
    return max(1, int(round(1000.0 / max(fps, 0.1))))


class AutoZeroTracker:
    """
    若最近 FORCE_AUTOZERO_SEC 秒内深度无明显变化，且估计力较低，
    则把当前深度当作新零点（材料回弹残变形）。
    """

    def __init__(self) -> None:
        self.window_s = float(getattr(config, "FORCE_AUTOZERO_SEC", 3.0))
        self.stable_mm = float(getattr(config, "FORCE_AUTOZERO_STABLE_MM", 0.08))
        self.max_force_n = float(getattr(config, "FORCE_AUTOZERO_MAX_FORCE_N", 1.0))
        self.history: deque[tuple[float, float]] = deque()
        self.indent_offset = 0.0
        self.last_zero_t = 0.0
        self.zeroed = False

    def reset(self) -> None:
        self.history.clear()
        self.indent_offset = 0.0
        self.last_zero_t = 0.0
        self.zeroed = False

    def update(self, indent_mm: float, model: ForceModel) -> tuple[float, float, bool]:
        """
        返回 (d_eff, force_n, did_autozero)。
        d_eff = indent - offset，用于测力。
        """
        now = time.monotonic()
        self.history.append((now, float(indent_mm)))
        while self.history and now - self.history[0][0] > self.window_s:
            self.history.popleft()

        d_eff = float(indent_mm) - self.indent_offset
        force_n = model.predict(d_eff, clip=True)
        did_zero = False

        # 窗口需基本铺满，避免刚启动就回零
        if len(self.history) >= 3:
            span = now - self.history[0][0]
            if span >= self.window_s * 0.9:
                ds = np.asarray([d for _, d in self.history], dtype=np.float64)
                peak_to_peak = float(ds.max() - ds.min())
                d_med = float(np.median(ds))
                d_eff_med = d_med - self.indent_offset
                f_est = model.predict(d_eff_med, clip=False)

                stable = peak_to_peak <= self.stable_mm
                low_force = f_est <= self.max_force_n
                # 冷却：刚回零后短时间不再重复触发
                cooled = (now - self.last_zero_t) >= self.window_s

                if stable and low_force and cooled:
                    # 只有 offset 真有变化才算一次回零（避免刷屏）
                    if abs(d_med - self.indent_offset) > 0.5 * self.stable_mm or not self.zeroed:
                        self.indent_offset = d_med
                        self.last_zero_t = now
                        self.zeroed = True
                        did_zero = True
                        d_eff = float(indent_mm) - self.indent_offset
                        force_n = 0.0
                    else:
                        # 已在静止零点附近：强制显示 0
                        force_n = 0.0
                elif not stable:
                    self.zeroed = False

        return d_eff, force_n, did_zero


def run_force_measure(model_path: str, window: str) -> None:
    if not os.path.exists(config.CALIBRATION_OUTPUT):
        raise SystemExit(f"缺少 {config.CALIBRATION_OUTPUT}")
    if not os.path.exists(model_path):
        raise SystemExit(f"缺少 {model_path}，请先运行: python calibrate_force.py")

    calib = StereoCalib.load()
    model = ForceModel.load(model_path)
    params = MarkerParams.from_config()
    ref = TactileReference.empty()
    autozero = AutoZeroTracker()
    fmax = model.force_max_N

    print(window)
    print(model.summary())
    print("无接触时按 r 采集参考帧，再按压读出力 (N)")
    print(
        f"自动回零: {autozero.window_s:.0f}s 内深度变化 < {autozero.stable_mm:.2f}mm "
        f"且估计力 < {autozero.max_force_n:.1f}N → 视为 0N 并更新零点"
    )
    print("q退出 | r参考帧(同时重置自动零点)")

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    with StereoCamera() as cam:
        while True:
            ok, left, right = cam.read()
            if not ok or left is None or right is None:
                if cv2.waitKey(_wait_ms()) & 0xFF in (ord("q"), 27):
                    break
                continue

            result = process_frame(left, right, calib, params)
            delta_z, valid = compute_indentation(result, ref)
            indent = indent_feature_from_deltas(delta_z, valid)

            force_n = 0.0
            raw_force = 0.0
            d_eff = None
            did_zero = False
            if indent is not None and ref.valid():
                d_eff, force_n, did_zero = autozero.update(indent, model)
                raw_force = model.predict(d_eff, clip=False)
                if did_zero:
                    print(
                        f"[自动回零] 新零点 d={autozero.indent_offset:.3f} mm  "
                        f"(材料静止约 {autozero.window_s:.0f}s)"
                    )

            vis_l = draw_markers(left, result.left_markers, "L")
            vis_r = draw_markers(right, result.right_markers, "R")
            if ref.valid() and np.any(valid):
                for pl, dz, ok_pt in zip(result.matched_l, delta_z, valid):
                    if not ok_pt:
                        continue
                    color = depth_to_color(max(0.0, float(dz)), h_max=2.0)
                    cv2.circle(vis_l, (int(pl[0]), int(pl[1])), 6, color, -1)

            preview = make_preview(vis_l, vis_r)
            ref_txt = "OK" if ref.valid() else "NONE (press r)"
            if d_eff is not None:
                d_txt = f"{d_eff:.3f}"
            elif indent is not None:
                d_txt = f"{indent:.3f}"
            else:
                d_txt = "n/a"
            tip = (
                f"F={force_n:.2f} N  d={d_txt} mm  match={len(result.matched_l)}  "
                f"ref={ref_txt}  {model.mode}"
            )
            if autozero.zeroed and ref.valid():
                tip += "  [ZERO]"
            if raw_force > fmax + 0.05:
                tip += "  [CLIPPED]"
            cv2.putText(
                preview, tip, (12, preview.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2,
            )
            bar_w = int(np.clip(force_n / max(fmax, 1e-6), 0, 1) * 300)
            cv2.rectangle(preview, (12, 82), (312, 106), (60, 60, 60), -1)
            cv2.rectangle(
                preview, (12, 82), (12 + bar_w, 106),
                depth_to_color(force_n, h_max=fmax), -1,
            )
            status = (
                f"autozero: stable<{autozero.stable_mm:.2f}mm / {autozero.window_s:.0f}s  "
                f"offset={autozero.indent_offset:.3f}mm"
            )
            cv2.putText(
                preview, model.summary()[:90],
                (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1,
            )
            cv2.putText(
                preview, status,
                (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 255, 180), 1,
            )
            cv2.imshow(window, preview)

            key = cv2.waitKey(_wait_ms()) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                ref = capture_reference(result)
                autozero.reset()
                print(f"已采集参考帧: {len(ref.pixels)} 点（自动零点已重置）")

    cv2.destroyAllWindows()
