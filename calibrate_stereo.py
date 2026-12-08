"""空气中双目标定，输出 stereo_calibration.npz"""

from __future__ import annotations

import glob
import os

import cv2
import numpy as np

import config


def load_pairs():
    left_files = sorted(glob.glob(os.path.join(config.CAPTURE_DIR, "left_*.png")))
    pairs = []
    for lp in left_files:
        rp = lp.replace("left_", "right_", 1)
        if os.path.exists(rp):
            pairs.append((lp, rp))
    return pairs


def collect_points(pairs, pattern_size, square_size_mm):
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : pattern_size[0], 0 : pattern_size[1]].T.reshape(-1, 2)
    objp *= square_size_mm

    objpoints, imgpoints_l, imgpoints_r = [], [], []
    image_size = None
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for lp, rp in pairs:
        left, right = cv2.imread(lp), cv2.imread(rp)
        if left is None or right is None:
            continue
        gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        image_size = (gl.shape[1], gl.shape[0])
        fl, cl = cv2.findChessboardCorners(gl, pattern_size, flags)
        fr, cr = cv2.findChessboardCorners(gr, pattern_size, flags)
        if not (fl and fr):
            print("跳过:", os.path.basename(lp))
            continue
        cl = cv2.cornerSubPix(gl, cl, (11, 11), (-1, -1), criteria)
        cr = cv2.cornerSubPix(gr, cr, (11, 11), (-1, -1), criteria)
        objpoints.append(objp.copy())
        imgpoints_l.append(cl)
        imgpoints_r.append(cr)
        print("有效:", os.path.basename(lp))

    return objpoints, imgpoints_l, imgpoints_r, image_size


def main() -> None:
    pattern_size = (config.CHECKERBOARD_COLS, config.CHECKERBOARD_ROWS)
    pairs = load_pairs()
    if not pairs:
        raise SystemExit(f"没有图像，请先运行 capture_calibration_images.py")

    objpoints, imgpoints_l, imgpoints_r, image_size = collect_points(
        pairs, pattern_size, config.SQUARE_SIZE_MM
    )
    if len(objpoints) < config.MIN_VALID_PAIRS:
        raise SystemExit(f"有效图像不足: {len(objpoints)}/{config.MIN_VALID_PAIRS}")

    _, K_l, d_l, _, _ = cv2.calibrateCamera(objpoints, imgpoints_l, image_size, None, None)
    _, K_r, d_r, _, _ = cv2.calibrateCamera(objpoints, imgpoints_r, image_size, None, None)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    rms, K_l, d_l, K_r, d_r, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpoints_l, imgpoints_r,
        K_l, d_l, K_r, d_r, image_size,
        criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC,
    )

    R_r2l, T_r2l = R.T, (-R.T @ T).reshape(3, 1)

    print(f"\n标定完成，RMS = {rms:.4f} px")
    print("K_left:\n", K_l)
    print("K_right:\n", K_r)
    print("LRR (R_right_to_left):\n", R_r2l)
    print("LTR:", T_r2l.ravel())
    print(f"基线: {np.linalg.norm(T):.2f} mm")

    np.savez(
        config.CALIBRATION_OUTPUT,
        rms=rms,
        K_left=K_l, dist_left=d_l,
        K_right=K_r, dist_right=d_r,
        R_left_to_right=R, T_left_to_right=T,
        R_right_to_left=R_r2l, T_right_to_left=T_r2l,
        E=E, F=F, image_size=np.array(image_size),
        square_size_mm=config.SQUARE_SIZE_MM,
        num_images=len(objpoints),
    )
    print(f"已保存: {config.CALIBRATION_OUTPUT}")


if __name__ == "__main__":
    main()
