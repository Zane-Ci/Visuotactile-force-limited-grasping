from __future__ import annotations

import time

import cv2
import numpy as np

import config


def _open_capture(index: int) -> cv2.VideoCapture:
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    last_cap: cv2.VideoCapture | None = None

    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(20):
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap
            time.sleep(0.05)
        last_cap = cap

    if last_cap is not None and last_cap.isOpened():
        return last_cap

    raise RuntimeError(f"无法打开相机 index={index}，请运行 detect_cameras.py")


def _split_sbs(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = frame.shape[:2]
    mid = w // 2
    return frame[:, :mid].copy(), frame[:, mid:].copy()


class StereoCamera:
    def __init__(
        self,
        mode: str | None = None,
        stereo_index: int | None = None,
        left_index: int | None = None,
        right_index: int | None = None,
    ) -> None:
        self.mode = mode or config.CAMERA_MODE
        self.stereo_index = stereo_index if stereo_index is not None else config.STEREO_CAMERA_INDEX
        self.left_index = left_index if left_index is not None else config.LEFT_CAMERA_INDEX
        self.right_index = right_index if right_index is not None else config.RIGHT_CAMERA_INDEX

        self.cap: cv2.VideoCapture | None = None
        self.left_cap: cv2.VideoCapture | None = None
        self.right_cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        if self.mode == "sbs":
            self.cap = _open_capture(self.stereo_index)
            print(f"已打开 SBS 双目相机 index={self.stereo_index}")
            return

        if self.mode != "dual":
            raise ValueError(f"未知 CAMERA_MODE: {self.mode}")

        # 先开右再开左，Windows 上更稳定
        self.right_cap = _open_capture(self.right_index)
        time.sleep(0.5)
        self.left_cap = _open_capture(self.left_index)
        print(f"已打开双相机: left={self.left_index}, right={self.right_index}")

    def read(self) -> tuple[bool, np.ndarray | None, np.ndarray | None]:
        if self.mode == "sbs":
            if self.cap is None:
                raise RuntimeError("相机未打开")
            ok, frame = self.cap.read()
            if not ok or frame is None:
                return False, None, None
            left, right = _split_sbs(frame)
            return True, left, right

        if self.left_cap is None or self.right_cap is None:
            raise RuntimeError("相机未打开")
        ok_l, left = self.left_cap.read()
        ok_r, right = self.right_cap.read()
        if not ok_l or not ok_r or left is None or right is None:
            return False, None, None
        return True, left, right

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.left_cap is not None:
            self.left_cap.release()
            self.left_cap = None
        if self.right_cap is not None:
            self.right_cap.release()
            self.right_cap = None

    def __enter__(self) -> "StereoCamera":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def make_preview(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    vis_l = left.copy()
    vis_r = right.copy()
    cv2.putText(vis_l, "LEFT", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    cv2.putText(vis_r, "RIGHT", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    h = max(vis_l.shape[0], vis_r.shape[0])
    if vis_l.shape[0] != h:
        scale = h / vis_l.shape[0]
        vis_l = cv2.resize(vis_l, (int(vis_l.shape[1] * scale), h))
    if vis_r.shape[0] != h:
        scale = h / vis_r.shape[0]
        vis_r = cv2.resize(vis_r, (int(vis_r.shape[1] * scale), h))
    preview = np.hstack([vis_l, vis_r])
    mid = preview.shape[1] // 2
    cv2.line(preview, (mid, 0), (mid, preview.shape[0]), (0, 255, 255), 2)
    return preview
