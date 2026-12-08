"""力–形变标定模型：多项式 / PCHIP 样条。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator

import config


@dataclass
class ForceModel:
    """
    mode:
      - \"poly\":   F = polyval(coeffs, d)  （最小二乘，不强制过结点）
      - \"pchip\":  F = PCHIP(d; knots)     （过清洗后各档均值）
    """

    mode: str
    coeffs: np.ndarray
    probe_area_mm2: float
    force_max_N: float
    fit_force_max_N: float = 3.0
    deform_mean_mm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    force_levels_N: np.ndarray = field(default_factory=lambda: np.zeros(0))
    r2: float = 0.0
    rmse_N: float = 0.0
    degree: int = 2
    delta0_mm: float = 0.0
    _spline: object | None = field(default=None, repr=False, compare=False)

    @classmethod
    def load(cls, path: str) -> "ForceModel":
        if not os.path.exists(path):
            raise FileNotFoundError(f"缺少力标定文件: {path}，请先运行 calibrate_force.py")
        data = np.load(path, allow_pickle=False)
        mode = str(data["mode"]) if "mode" in data.files else "poly"
        # np.array(string) 存的是 0-d array
        if hasattr(mode, "item"):
            mode = str(mode)
        model = cls(
            mode=mode,
            coeffs=np.asarray(data["coeffs"], dtype=np.float64) if "coeffs" in data.files else np.zeros(3),
            probe_area_mm2=float(data["probe_area_mm2"]),
            force_max_N=float(data["force_max_N"]),
            fit_force_max_N=float(data["fit_force_max_N"]) if "fit_force_max_N" in data.files else float(data["force_max_N"]),
            deform_mean_mm=np.asarray(data["deform_mean_mm"], dtype=np.float64) if "deform_mean_mm" in data.files else np.zeros(0),
            force_levels_N=np.asarray(data["force_N"], dtype=np.float64) if "force_N" in data.files else np.zeros(0),
            r2=float(data["r2"]) if "r2" in data.files else 0.0,
            rmse_N=float(data["rmse_N"]) if "rmse_N" in data.files else 0.0,
            degree=int(data["degree"]) if "degree" in data.files else 2,
            delta0_mm=float(data["delta0_mm"]) if "delta0_mm" in data.files else 0.0,
        )
        model._build_spline()
        return model

    def _build_spline(self) -> None:
        self._spline = None
        if self.mode != "pchip":
            return
        if len(self.deform_mean_mm) < 2:
            return
        order = np.argsort(self.deform_mean_mm)
        xs = np.asarray(self.deform_mean_mm, dtype=np.float64)[order]
        ys = np.asarray(self.force_levels_N, dtype=np.float64)[order]
        keep = np.ones(len(xs), dtype=bool)
        keep[1:] = np.diff(xs) > 1e-9
        xs, ys = xs[keep], ys[keep]
        if len(xs) < 2:
            return
        self.deform_mean_mm = xs
        self.force_levels_N = ys
        self._spline = PchipInterpolator(xs, ys, extrapolate=True)

    def predict(self, indent_mm: float, clip: bool = True) -> float:
        if not np.isfinite(indent_mm):
            return 0.0
        d = float(indent_mm)

        if self.mode == "pchip" and self._spline is not None:
            f = float(self._spline(d))
        elif self.mode == "poly":
            f = float(np.polyval(self.coeffs, d))
        else:
            # fallback piecewise
            xs = self.deform_mean_mm
            ys = self.force_levels_N
            if len(xs) >= 2:
                f = float(np.interp(d, xs, ys))
            else:
                f = 0.0

        f = max(0.0, f)
        if clip:
            f = float(np.clip(f, 0.0, self.force_max_N))
        return f

    def summary(self) -> str:
        if self.mode == "poly":
            terms = " + ".join(
                f"{c:.3g}*d^{self.degree - i}" if self.degree - i > 1
                else (f"{c:.3g}*d" if self.degree - i == 1 else f"{c:.3g}")
                for i, c in enumerate(self.coeffs)
            )
            return (
                f"POLY A={self.probe_area_mm2:.0f}mm^2  F={terms}  "
                f"R2={self.r2:.3f} RMSE={self.rmse_N:.2f}N  0-{self.force_max_N:.0f}N"
            )
        pts = ", ".join(
            f"{f:.0f}N@{d:.3f}mm"
            for f, d in zip(self.force_levels_N, self.deform_mean_mm)
        )
        return f"PCHIP A={self.probe_area_mm2:.0f}mm^2  [{pts}]  0-{self.force_max_N:.0f}N"


def indent_feature_from_deltas(delta_z: np.ndarray, valid: np.ndarray) -> float | None:
    if not np.any(valid):
        return None
    return float(np.median(delta_z[valid]))
