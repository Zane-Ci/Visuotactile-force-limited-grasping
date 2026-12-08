"""
固定接触面积的力-深度标定采集。

用法:
  python capture_force_calib.py          # 使用 config.FORCE_SAMPLE_NS
  python capture_force_1_3N.py          # 只采 1 N / 3 N

操作（先点击 OpenCV 窗口）:
  r / 空格   按当前目标力保存
  n / ]      下一档
  p / [      上一档
  数字键     跳到对应牛顿档（若阶梯中有）或第 i 档
  b          无接触参考帧
  m          匹配线
  q / ESC    退出
"""

from __future__ import annotations

import json
import os
from datetime import datetime

import cv2
import numpy as np

import config
from marker_detect import MarkerParams, draw_markers
from stereo_camera import StereoCamera, make_preview
from stereo_match import draw_matches
from tactile import (
    StereoCalib,
    TactileReference,
    capture_reference,
    compute_indentation,
    process_frame,
)

WINDOW = "Force Calib Capture"


def _wait_ms() -> int:
    fps = float(getattr(config, "PREVIEW_FPS", 4))
    return max(1, int(round(1000.0 / max(fps, 0.1))))


def force_levels() -> list[float]:
    return [float(x) for x in getattr(
        config, "FORCE_SAMPLE_NS",
        [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
    )]


def force_dir(force_n: float) -> str:
    root = getattr(config, "FORCE_CALIB_DIR", "force_calib_data")
    name = f"force_{force_n:.1f}N"
    path = os.path.join(root, name)
    os.makedirs(path, exist_ok=True)
    return path


def count_saved(force_n: float) -> int:
    folder = force_dir(force_n)
    return len([f for f in os.listdir(folder) if f.startswith("left_")])


def save_sample(
    left: np.ndarray,
    right: np.ndarray,
    preview: np.ndarray,
    force_n: float,
    result,
    ref: TactileReference,
    delta_z: np.ndarray,
    valid: np.ndarray,
) -> str:
    folder = force_dir(force_n)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    idx = count_saved(force_n) + 1
    base = f"{idx:03d}_{stamp}"

    lp = os.path.join(folder, f"left_{base}.png")
    rp = os.path.join(folder, f"right_{base}.png")
    pp = os.path.join(folder, f"preview_{base}.png")
    cv2.imwrite(lp, left)
    cv2.imwrite(rp, right)
    cv2.imwrite(pp, preview)

    indents = delta_z[valid] if np.any(valid) else np.array([], dtype=np.float64)
    pos_indents = indents[indents > 0] if len(indents) else indents
    z_vals = result.points3d[result.valid_mask, 2] if np.any(result.valid_mask) else np.array([])

    meta = {
        "target_force_N": float(force_n),
        "measured_force_N": None,  # 你确认测力计读数后可手填，或之后告诉我统一改
        "probe_area_mm2": float(getattr(config, "FORCE_PROBE_AREA_MM2", 79.0)),
        "left": os.path.basename(lp),
        "right": os.path.basename(rp),
        "preview": os.path.basename(pp),
        "time": stamp,
        "match_count": int(len(result.matched_l)),
        "left_marker_count": int(result.left_count),
        "right_marker_count": int(result.right_count),
        "has_reference": bool(ref.valid()),
        "indent_median_mm": float(np.median(pos_indents)) if len(pos_indents) else None,
        "indent_mean_mm": float(np.mean(pos_indents)) if len(pos_indents) else None,
        "indent_max_mm": float(np.max(pos_indents)) if len(pos_indents) else None,
        "z_median_mm": float(np.median(z_vals)) if len(z_vals) else None,
        "z_mean_mm": float(np.mean(z_vals)) if len(z_vals) else None,
        "note": "measured_force_N 留空；若读数与 target 一致可直接用 target_force_N 拟合",
    }
    mp = os.path.join(folder, f"meta_{base}.json")
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 便于事后批量拟合的点表
    if len(result.matched_l) > 0:
        pts = {
            "matched_l": result.matched_l.tolist(),
            "matched_r": result.matched_r.tolist(),
            "points3d": result.points3d.tolist(),
            "valid_mask": result.valid_mask.astype(bool).tolist(),
            "delta_z_mm": delta_z.tolist() if len(delta_z) else [],
            "delta_z_valid": valid.astype(bool).tolist() if len(valid) else [],
        }
        with open(os.path.join(folder, f"points_{base}.json"), "w", encoding="utf-8") as f:
            json.dump(pts, f, ensure_ascii=False, indent=2)

    return folder


def main(levels: list[float] | None = None) -> None:
    if not os.path.exists(config.CALIBRATION_OUTPUT):
        raise SystemExit(f"缺少 {config.CALIBRATION_OUTPUT}，请先运行 calibrate_stereo.py")

    levels = [float(x) for x in (levels if levels is not None else force_levels())]
    if not levels:
        raise SystemExit("目标力阶梯为空")
    area = float(getattr(config, "FORCE_PROBE_AREA_MM2", 79.0))
    calib = StereoCalib.load()
    params = MarkerParams.from_config()
    ref = TactileReference.empty()
    level_i = 0
    show_match = False

    print("固定接触面积力-深度采集")
    print(f"探头面积 = {area:.1f} mm^2")
    print(f"目标力阶梯 (N): {levels}")
    print("流程: 接近 0 N 按 b 建参考 -> 调到目标力稳定 -> 按 r 保存 -> n 下一档")
    print("按键: r保存 | n/p换档 | 1/3跳档(若在阶梯中) | b参考 | m匹配线 | q退出")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    with StereoCamera() as cam:
        while True:
            ok, left, right = cam.read()
            if not ok or left is None or right is None:
                if cv2.waitKey(_wait_ms()) & 0xFF in (ord("q"), 27):
                    break
                continue

            force_n = levels[level_i]
            result = process_frame(left, right, calib, params)
            delta_z, valid = compute_indentation(result, ref)

            vis_l = draw_markers(left, result.left_markers, "L")
            vis_r = draw_markers(right, result.right_markers, "R")

            if show_match and len(result.matched_l) > 0:
                preview = draw_matches(vis_l, vis_r, result.matched_l, result.matched_r)
            else:
                preview = make_preview(vis_l, vis_r)

            med_indent = 0.0
            if np.any(valid):
                pos = delta_z[valid & (delta_z > 0)]
                if len(pos):
                    med_indent = float(np.median(pos))

            saved = count_saved(force_n)
            tip1 = (
                f"TARGET {force_n:.0f} N  [{level_i + 1}/{len(levels)}]  "
                f"saved={saved}  area={area:.0f}mm2"
            )
            tip2 = (
                f"match={len(result.matched_l)}  ref={'OK' if ref.valid() else 'NONE(press b)'}  "
                f"median_dz={med_indent:.3f}mm"
            )
            cv2.putText(preview, tip1, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
            cv2.putText(preview, tip2, (12, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 2)
            cv2.putText(
                preview, "r=save  n/p=next/prev  b=ref  q=quit",
                (12, preview.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1,
            )

            bar_x0, bar_y0, bar_w, bar_h = 12, 86, 320, 16
            cv2.rectangle(preview, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (50, 50, 50), -1)
            fmax = max(levels) if levels else 3.0
            fill = int(bar_w * float(np.clip(force_n / max(fmax, 1e-6), 0, 1)))
            cv2.rectangle(preview, (bar_x0, bar_y0), (bar_x0 + fill, bar_y0 + bar_h), (0, 180, 255), -1)

            cv2.imshow(WINDOW, preview)
            key = cv2.waitKey(_wait_ms()) & 0xFF

            if key in (ord("q"), 27):
                break
            if key in (ord("r"), ord(" ")):
                folder = save_sample(
                    left, right, preview, force_n, result, ref, delta_z, valid,
                )
                print(
                    f"[保存] {force_n:.1f} N  match={len(result.matched_l)}  "
                    f"median_dz={med_indent:.3f} mm  -> {folder}"
                )
            if key in (ord("n"), ord("]")):
                level_i = min(len(levels) - 1, level_i + 1)
                print(f"目标力 -> {levels[level_i]:.1f} N")
            if key in (ord("p"), ord("[")):
                level_i = max(0, level_i - 1)
                print(f"目标力 -> {levels[level_i]:.1f} N")
            if key == ord("b"):
                ref = capture_reference(result)
                print(f"已设无接触参考: {len(ref.pixels)} 点")
            if key == ord("m"):
                show_match = not show_match
            # 数字键: 若阶梯里有对应牛顿数则跳转，否则按索引跳转
            if ord("0") <= key <= ord("9"):
                digit = key - ord("0")
                jumped = False
                for i, f in enumerate(levels):
                    if abs(f - float(digit)) < 1e-6:
                        level_i = i
                        jumped = True
                        break
                if not jumped and digit < len(levels):
                    level_i = digit
                print(f"目标力 -> {levels[level_i]:.1f} N")

    cv2.destroyAllWindows()
    print(f"\n数据目录: {getattr(config, 'FORCE_CALIB_DIR', 'force_calib_data')}/force_XN/")
    print("采完后运行 calibrate_force.py 重新拟合 0-3N 曲线。")


if __name__ == "__main__":
    main()
