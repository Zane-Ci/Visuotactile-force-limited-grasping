"""
实时接触深度 / 力反馈代理预览（双材料中空指尖）。

用法:
  python preview_force.py

说明:
  - 相机透过中空腔体直接观测柔性材料背面的白色 Marker
  - 使用空气中双目三角测量，无需 RSRT 折射校正
  - force_proxy：相对无接触参考帧的中位压痕深度（mm）

按键: q 退出 | r 在无接触时采集/重置参考帧
"""

from __future__ import annotations

import os

import cv2
import numpy as np

import config
from marker_detect import MarkerParams, draw_markers
from stereo_camera import StereoCamera, make_preview
from tactile import (
    StereoCalib,
    TactileReference,
    capture_reference,
    compute_indentation,
    depth_to_color,
    force_proxy_from_result,
    process_frame,
)

WINDOW = "Force / Depth Preview"


def _wait_ms() -> int:
    fps = float(getattr(config, "PREVIEW_FPS", 4))
    return max(1, int(round(1000.0 / max(fps, 0.1))))


def main() -> None:
    if not os.path.exists(config.CALIBRATION_OUTPUT):
        raise SystemExit(f"缺少 {config.CALIBRATION_OUTPUT}，请先运行 calibrate_stereo.py")

    calib = StereoCalib.load()
    params = MarkerParams.from_config()
    ref = TactileReference.empty()
    h_max = float(getattr(config, "FORCE_PROXY_MAX_MM", 3.0))

    print("双材料中空指尖 — 力反馈预览")
    print("无接触时按 r 采集参考帧；按压后观察 force_proxy。")
    print("q退出 | r参考帧")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    with StereoCamera() as cam:
        while True:
            ok, left, right = cam.read()
            if not ok or left is None or right is None:
                if cv2.waitKey(_wait_ms()) & 0xFF in (ord("q"), 27):
                    break
                continue

            result = process_frame(left, right, calib, params)
            delta_z, valid = compute_indentation(result, ref)

            vis_l = draw_markers(left, result.left_markers, "L")
            vis_r = draw_markers(right, result.right_markers, "R")

            force_proxy, mean_indent, max_indent = force_proxy_from_result(result, ref)

            if ref.valid() and np.any(valid):
                indents = np.maximum(delta_z[valid], 0.0)
                for (pl, _), dz, ok in zip(zip(result.matched_l, result.matched_r), delta_z, valid):
                    if not ok:
                        continue
                    color = depth_to_color(max(0.0, dz), h_max)
                    cv2.circle(vis_l, (int(pl[0]), int(pl[1])), 6, color, -1)

            preview = make_preview(vis_l, vis_r)
            ref_txt = "OK" if ref.valid() else "NONE (press r)"
            tip = (
                f"match={len(result.matched_l)}  ref={ref_txt}  "
                f"force={force_proxy:.2f}  mean={mean_indent:.2f}  max={max_indent:.2f} mm"
            )
            cv2.putText(
                preview, tip, (12, preview.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
            )
            bar_w = int(np.clip(force_proxy / h_max, 0, 1) * 300)
            cv2.rectangle(preview, (12, 82), (312, 106), (60, 60, 60), -1)
            cv2.rectangle(preview, (12, 82), (12 + bar_w, 106), depth_to_color(force_proxy, h_max), -1)
            cv2.putText(
                preview, "indentation (air triangulation)", (320, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1,
            )

            cv2.imshow(WINDOW, preview)
            key = cv2.waitKey(_wait_ms()) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                ref = capture_reference(result)
                print(f"已采集参考帧: {len(ref.pixels)} 点")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
