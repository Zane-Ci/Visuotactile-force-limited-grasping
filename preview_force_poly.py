"""
实时法向力测量 — 多项式最小二乘模型（不强制过标定结点）。

用法:
  python preview_force_poly.py

先跑: python calibrate_force.py
按键: r 参考帧 | q 退出
"""

from __future__ import annotations

import config
from force_measure_app import run_force_measure


if __name__ == "__main__":
    path = getattr(config, "FORCE_CALIB_POLY", "force_calibration_poly.npz")
    run_force_measure(path, "Force Measure POLY")
