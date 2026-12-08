"""检测相机并推荐 config.py 设置。运行: python detect_cameras.py"""

import time

import cv2


def probe(index: int) -> dict | None:
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        shape = None
        for _ in range(15):
            ok, frame = cap.read()
            if ok and frame is not None:
                shape = frame.shape
                break
            time.sleep(0.05)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if shape is not None:
            return {"index": index, "width": w, "height": h, "shape": shape}
    return None


def main() -> None:
    print("扫描相机 0-5 ...\n")
    found = []
    for i in range(6):
        info = probe(i)
        if info:
            found.append(info)
            print(
                f"  相机 {info['index']}: {info['width']}x{info['height']}, "
                f"实际帧 shape={info['shape']}"
            )
        else:
            print(f"  相机 {i}: 不可用")

    if not found:
        print("\n未检测到可用相机")
        return

    print("\n推荐配置:")
    groups: dict[tuple[int, int], list[int]] = {}
    for c in found:
        key = (c["width"], c["height"])
        groups.setdefault(key, []).append(c["index"])

    pairs = [(k, v) for k, v in groups.items() if len(v) >= 2]
    if pairs:
        (w, h), ids = max(pairs, key=lambda item: item[0][0] * item[0][1])
        print(f'  CAMERA_MODE = "dual"')
        print(f"  LEFT_CAMERA_INDEX = {ids[0]}")
        print(f"  RIGHT_CAMERA_INDEX = {ids[1]}  # 两个独立 {w}x{h} 相机")
        return

    # 只有一个宽屏设备时才推荐 sbs
    sbs = [
        c for c in found
        if c["width"] % 2 == 0 and 1.1 <= (c["width"] / c["height"]) <= 1.8
    ]
    if sbs:
        c = max(sbs, key=lambda x: x["width"] * x["height"])
        print(f'  CAMERA_MODE = "sbs"')
        print(f"  STEREO_CAMERA_INDEX = {c['index']}")
        return

    c = max(found, key=lambda x: x["width"] * x["height"])
    print(f'  CAMERA_MODE = "dual"')
    print(f"  LEFT_CAMERA_INDEX = {c['index']}")


if __name__ == "__main__":
    main()
