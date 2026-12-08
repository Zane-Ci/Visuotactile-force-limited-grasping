"""
采集双目标定图像。

按键（请先鼠标点击 OpenCV 窗口，确保窗口在最前）：
  空格  - 左右都检测到棋盘时保存
  s     - 强制保存（不检测棋盘，备用）
  c     - 切换角点显示
  q     - 退出
"""

from __future__ import annotations

import os
from datetime import datetime

import cv2

import config
from stereo_camera import StereoCamera, make_preview

WINDOW = "Stereo Calibration Capture"


def find_corners(gray, pattern_size):
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        + cv2.CALIB_CB_NORMALIZE_IMAGE
        + cv2.CALIB_CB_FAST_CHECK
    )
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not found:
        return False, None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, corners


def save_pair(left, right, counter: int) -> int:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    lp = os.path.join(config.CAPTURE_DIR, f"left_{counter:03d}_{stamp}.png")
    rp = os.path.join(config.CAPTURE_DIR, f"right_{counter:03d}_{stamp}.png")
    cv2.imwrite(lp, left)
    cv2.imwrite(rp, right)
    print(f"已保存第 {counter + 1} 组")
    return counter + 1


def main() -> None:
    pattern_size = (config.CHECKERBOARD_COLS, config.CHECKERBOARD_ROWS)
    os.makedirs(config.CAPTURE_DIR, exist_ok=True)
    counter = len([f for f in os.listdir(config.CAPTURE_DIR) if f.startswith("left_")])

    print("模式:", config.CAMERA_MODE)
    if config.CAMERA_MODE == "sbs":
        print("SBS 相机索引:", config.STEREO_CAMERA_INDEX)
    else:
        print("左目:", config.LEFT_CAMERA_INDEX, "  右目:", config.RIGHT_CAMERA_INDEX)
    print("棋盘格:", pattern_size[0], "x", pattern_size[1], "  方格:", config.SQUARE_SIZE_MM, "mm")
    print("空格=保存(需检测到棋盘) | s=强制保存 | c=角点 | q=退出")
    print("重要: 请用打印的纸质标定板，不要用电脑屏幕显示！")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    show_corners = True
    fail_count = 0
    frame_id = 0
    found_l = found_r = False
    corners_l = corners_r = None

    with StereoCamera() as cam:
        while True:
            ok, left, right = cam.read()
            if not ok or left is None or right is None:
                fail_count += 1
                if fail_count >= 30:
                    print("连续读取失败，请检查相机连接")
                    break
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), 27):
                    break
                continue
            fail_count = 0

            # 每 3 帧检测一次棋盘，避免卡顿导致按键无响应
            if frame_id % 3 == 0:
                small_l = cv2.resize(left, None, fx=0.5, fy=0.5)
                small_r = cv2.resize(right, None, fx=0.5, fy=0.5)
                gray_l = cv2.cvtColor(small_l, cv2.COLOR_BGR2GRAY)
                gray_r = cv2.cvtColor(small_r, cv2.COLOR_BGR2GRAY)
                found_l, corners_l = find_corners(gray_l, pattern_size)
                found_r, corners_r = find_corners(gray_r, pattern_size)
                if found_l and corners_l is not None:
                    corners_l = corners_l * 2.0
                if found_r and corners_r is not None:
                    corners_r = corners_r * 2.0
            frame_id += 1

            vis_l, vis_r = left.copy(), right.copy()
            if show_corners:
                if found_l and corners_l is not None:
                    cv2.drawChessboardCorners(vis_l, pattern_size, corners_l, found_l)
                if found_r and corners_r is not None:
                    cv2.drawChessboardCorners(vis_r, pattern_size, corners_r, found_r)

            preview = make_preview(vis_l, vis_r)
            ok_both = found_l and found_r
            status = "OK - SPACE保存" if ok_both else "NO BOARD - 用纸质标定板"
            cv2.putText(
                preview, f"saved={counter}  {status}",
                (20, preview.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0) if ok_both else (0, 0, 255), 2,
            )
            cv2.imshow(WINDOW, preview)

            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                show_corners = not show_corners
                print("角点显示:", "开" if show_corners else "关")
            if key == ord(" ") and ok_both:
                counter = save_pair(left, right, counter)
            if key == ord("s"):
                counter = save_pair(left, right, counter)
                print("(强制保存，未要求检测到棋盘)")

    cv2.destroyAllWindows()
    print(f"完成，共 {counter} 组")


if __name__ == "__main__":
    main()
