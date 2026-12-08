"""
固定接触面积力–形变标定（0 / 2 / 3 N，排除 1 N）。

流程:
  1. 用 0 N 参考帧重算每帧压痕 d
  2. 各力档内按正态分布 3σ（拉依达）剔除粗差
  3. 多项式：对全部保留样本最小二乘拟合 F(d)（不强制过结点）
  4. 样条：对各档清洗均值做 PCHIP 保单调插值
  5. 输出两套标定文件 + 对比曲线图

用法:
  python calibrate_force.py
"""

from __future__ import annotations

import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

import config


def pauta_mask(values: np.ndarray, k: float = 3.0, max_iter: int = 5) -> np.ndarray:
    """正态分布 3σ / 拉依达准则，迭代剔除粗大误差。"""
    x = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(x)
    if int(mask.sum()) < 3:
        return mask
    for _ in range(max_iter):
        idx = np.where(mask)[0]
        if len(idx) < 3:
            break
        mu = float(np.mean(x[idx]))
        sigma = float(np.std(x[idx], ddof=1))
        if sigma < 1e-12:
            break
        new_mask = mask.copy()
        new_mask[idx] = np.abs(x[idx] - mu) <= k * sigma
        if bool(np.array_equal(new_mask, mask)) or int(new_mask.sum()) < 2:
            break
        mask = new_mask
    return mask


def _stamp_ok(meta: dict, path: str, min_stamp: str | None) -> bool:
    if not min_stamp:
        return True
    stamp = str(meta.get("time") or "")
    if not stamp:
        m = re.search(r"(\d{8}_\d{6})", os.path.basename(path))
        stamp = m.group(1) if m else ""
    return bool(stamp) and stamp >= min_stamp


def _load_points(folder: str, min_stamp: str | None = None) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "points_*.json"))):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        meta_path = path.replace("points_", "meta_")
        meta = {}
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
        if not _stamp_ok(meta, path, min_stamp):
            continue
        rows.append({"points": data, "meta": meta, "path": path})
    return rows


def build_reference(zero_folder: str, min_stamp: str | None = None):
    rows = _load_points(zero_folder, min_stamp=min_stamp)
    if not rows:
        raise SystemExit(f"缺少 0 N 数据: {zero_folder}")
    best, best_n = None, -1
    for row in rows:
        valid = np.asarray(row["points"]["valid_mask"], dtype=bool)
        n = int(valid.sum())
        if n > best_n:
            best_n, best = n, row["points"]
    assert best is not None
    valid = np.asarray(best["valid_mask"], dtype=bool)
    pix = np.asarray(best["matched_l"], dtype=np.float64)[valid]
    z = np.asarray(best["points3d"], dtype=np.float64)[valid][:, 2]
    print(f"参考帧有效点数 = {len(pix)}, Z_med = {float(np.median(z)):.3f} mm")
    return pix, z


def frame_indent(data, ref_pix, ref_z, max_dist_px=40.0, min_assoc=3) -> float | None:
    ml = np.asarray(data["matched_l"], dtype=np.float64)
    pts = np.asarray(data["points3d"], dtype=np.float64)
    valid = np.asarray(data["valid_mask"], dtype=bool)
    if len(ml) == 0 or not np.any(valid):
        return None
    deltas = []
    for i in range(len(ml)):
        if not valid[i]:
            continue
        dist = np.linalg.norm(ref_pix - ml[i], axis=1)
        j = int(np.argmin(dist))
        if dist[j] <= max_dist_px:
            deltas.append(float(ref_z[j] - pts[i, 2]))
    if len(deltas) < min_assoc:
        return None
    return float(np.median(np.asarray(deltas, dtype=np.float64)))


def collect_by_force(root, ref_pix, ref_z, levels_used, min_stamp, min_assoc=3):
    used = set(float(x) for x in levels_used)
    by_force: dict[float, list[float]] = defaultdict(list)
    for folder in sorted(glob.glob(os.path.join(root, "force_*N"))):
        m = re.search(r"force_([0-9.]+)N", os.path.basename(folder))
        if not m:
            continue
        force = float(m.group(1))
        if force not in used:
            continue
        for row in _load_points(folder, min_stamp=min_stamp):
            d = frame_indent(row["points"], ref_pix, ref_z, min_assoc=min_assoc)
            if d is None:
                continue
            by_force[force].append(d)
    return by_force


def fit_poly_ls(deforms: np.ndarray, forces: np.ndarray, degree: int = 2):
    """全部样本最小二乘多项式，不强制过结点。"""
    coef = np.polyfit(deforms, forces, degree)
    pred = np.polyval(coef, deforms)
    ss_res = float(np.sum((forces - pred) ** 2))
    ss_tot = float(np.sum((forces - np.mean(forces)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean((forces - pred) ** 2)))
    return coef, {"r2": r2, "rmse_N": rmse, "degree": degree}


def main() -> None:
    root = getattr(config, "FORCE_CALIB_DIR", "force_calib_data")
    area = float(getattr(config, "FORCE_PROBE_AREA_MM2", 79.0))
    k = float(getattr(config, "PAUTA_K", 3.0))
    force_max = float(getattr(config, "FORCE_MAX_N", 3.0))
    levels_used = [float(x) for x in getattr(config, "FORCE_LEVELS_USED", [0.0, 2.0, 3.0])]
    min_stamp = getattr(config, "FORCE_CALIB_MIN_STAMP", None) or None
    poly_path = getattr(config, "FORCE_CALIB_POLY", "force_calibration_poly.npz")
    spline_path = getattr(config, "FORCE_CALIB_SPLINE", "force_calibration_spline.npz")
    poly_json = poly_path.replace(".npz", ".json")
    spline_json = spline_path.replace(".npz", ".json")

    ref_pix, ref_z = build_reference(os.path.join(root, "force_0.0N"), min_stamp)
    by_force = collect_by_force(root, ref_pix, ref_z, levels_used, min_stamp)
    if not by_force:
        raise SystemExit("没有可用样本")

    print(f"levels used (N): {levels_used}  (1N excluded)")
    print(f"A = {area:.1f} mm^2, force_max = {force_max:.1f} N")
    if min_stamp:
        print(f"session filter: stamp >= {min_stamp}")
    print("--- normal 3-sigma cleaning ---")

    report = []
    all_d, all_f = [], []
    means, stds, forces = [], [], []

    for force in sorted(by_force.keys()):
        vals = np.asarray(by_force[force], dtype=np.float64)
        mask = pauta_mask(vals, k=k)
        kept, rejected = vals[mask], vals[~mask]
        mu = float(np.mean(kept))
        sd = float(np.std(kept, ddof=1)) if len(kept) > 1 else 0.0
        print(
            f"  F={force:.1f} N: n={len(vals)} -> keep={len(kept)}  "
            f"d={mu:.4f}+/-{sd:.4f} mm  rejected={len(rejected)}"
        )
        if len(rejected):
            print(f"    rejected samples: {np.round(rejected, 3).tolist()}")
        report.append({
            "force_N": force,
            "n_raw": int(len(vals)),
            "n_kept": int(len(kept)),
            "deform_mean_mm": mu,
            "deform_std_mm": sd,
            "kept": [float(x) for x in kept],
            "rejected": [float(x) for x in rejected],
        })
        if len(kept) < 2 and force > 0:
            print(f"  skip {force}N: too few kept")
            continue
        forces.append(force)
        means.append(mu)
        stds.append(sd)
        for d in kept:
            all_d.append(float(d))
            all_f.append(float(force))

    if len(forces) < 2:
        raise SystemExit("有效力档不足")

    forces_a = np.asarray(forces, dtype=np.float64)
    deform_a = np.asarray(means, dtype=np.float64)
    std_a = np.asarray(stds, dtype=np.float64)
    d_all = np.asarray(all_d, dtype=np.float64)
    f_all = np.asarray(all_f, dtype=np.float64)

    # ----- 多项式：全体保留样本 LS，不强制过点 -----
    degree = int(getattr(config, "FORCE_POLY_DEGREE", 2))
    degree = min(degree, max(1, len(forces) - 1 + 1))  # 自由度不要离谱
    # 有 3 档时 degree=2 合适
    coef, poly_m = fit_poly_ls(d_all, f_all, degree=degree)
    print("--- polynomial (LS on all cleaned samples) ---")
    print(f"degree={degree}, coeffs(high->low)={coef}")
    print(f"R2={poly_m['r2']:.4f}, RMSE={poly_m['rmse_N']:.3f} N")
    for F, D in zip(forces_a, deform_a):
        print(f"  mean d={D:.4f} mm -> F_poly={float(np.polyval(coef, D)):.2f} N  (label {F:.1f})")

    np.savez(
        poly_path,
        mode=np.array("poly"),
        coeffs=np.asarray(coef, dtype=np.float64),
        degree=degree,
        deform_mean_mm=deform_a,
        deform_std_mm=std_a,
        force_N=forces_a,
        probe_area_mm2=area,
        force_max_N=force_max,
        fit_force_max_N=float(max(forces)),
        r2=float(poly_m["r2"]),
        rmse_N=float(poly_m["rmse_N"]),
        delta0_mm=float(deform_a[0]) if abs(forces_a[0]) < 1e-9 else 0.0,
        pauta_k=k,
        feature="recomputed_indent_vs_0N_ref",
    )
    with open(poly_json, "w", encoding="utf-8") as f:
        json.dump({
            "mode": "poly",
            "model": "F = polyval(coeffs, d_mm)  # least squares, not forced through knots",
            "coeffs": [float(c) for c in coef],
            "degree": degree,
            "r2": float(poly_m["r2"]),
            "rmse_N": float(poly_m["rmse_N"]),
            "probe_area_mm2": area,
            "force_max_N": force_max,
            "levels_used_N": levels_used,
            "knots_mean": [
                {"force_N": float(a), "deform_mm": float(b), "deform_std_mm": float(c)}
                for a, b, c in zip(forces_a, deform_a, std_a)
            ],
            "levels": report,
        }, f, ensure_ascii=False, indent=2)
    print(f"saved: {poly_path}")

    # ----- 样条：PCHIP 过清洗均值（保单调、光滑） -----
    print("--- PCHIP spline (through cleaned means) ---")
    for F, D in zip(forces_a, deform_a):
        print(f"  knot: {F:.1f} N <-> d={D:.4f} mm")

    np.savez(
        spline_path,
        mode=np.array("pchip"),
        coeffs=np.asarray(coef, dtype=np.float64),  # 备用
        degree=degree,
        deform_mean_mm=deform_a,
        deform_std_mm=std_a,
        force_N=forces_a,
        probe_area_mm2=area,
        force_max_N=force_max,
        fit_force_max_N=float(max(forces)),
        r2=1.0,
        rmse_N=0.0,
        delta0_mm=float(deform_a[0]) if abs(forces_a[0]) < 1e-9 else 0.0,
        pauta_k=k,
        feature="recomputed_indent_vs_0N_ref",
    )
    with open(spline_json, "w", encoding="utf-8") as f:
        json.dump({
            "mode": "pchip",
            "model": "F = PCHIP(d_mm; cleaned means)  # monotone cubic Hermite",
            "probe_area_mm2": area,
            "force_max_N": force_max,
            "levels_used_N": levels_used,
            "knots": [
                {"force_N": float(a), "deform_mm": float(b), "deform_std_mm": float(c)}
                for a, b, c in zip(forces_a, deform_a, std_a)
            ],
            "levels": report,
            "note": "PCHIP passes through PauTa-cleaned level means; good for soft-material monotone F(d).",
        }, f, ensure_ascii=False, indent=2)
    print(f"saved: {spline_path}")

    # ----- 对比图 -----
    plot_path = os.path.join(root, "force_deformation_curve.png")
    try:
        import matplotlib.pyplot as plt
        from force_model import ForceModel

        poly = ForceModel.load(poly_path)
        spline = ForceModel.load(spline_path)

        fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=130)
        # scatter all cleaned samples
        rng = np.random.default_rng(0)
        jitter = rng.normal(0, 0.03, size=len(f_all))
        ax.scatter(d_all, f_all + jitter, s=12, alpha=0.25, c="#7aa0c4", label="cleaned samples")
        ax.errorbar(
            deform_a, forces_a, xerr=np.maximum(std_a, 0), fmt="o",
            color="#1f4e79", ecolor="#1f4e79", capsize=4, ms=7, label="level mean +/- std",
        )
        xs = np.linspace(float(deform_a.min() - 0.05), float(deform_a.max() + 0.1), 400)
        ax.plot(xs, [poly.predict(x, clip=False) for x in xs], "-", color="#c45911", lw=2.2, label="poly LS")
        ax.plot(xs, [spline.predict(x, clip=False) for x in xs], "-", color="#548235", lw=2.2, label="PCHIP spline")
        ax.axhline(force_max, color="#999", ls=":", lw=1)
        ax.set_xlabel("Deformation d (mm)")
        ax.set_ylabel("Force F (N)")
        ax.set_title(f"Force-Deformation 0-{force_max:.0f}N (A={area:.0f} mm^2), levels={levels_used}")
        ax.set_ylim(-0.3, force_max + 0.6)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_path)
        plt.close(fig)
        print(f"curve plot: {plot_path}")
    except Exception as exc:
        print(f"plot skipped: {exc}")

    print("\nDone. Compare:")
    print("  python preview_force_poly.py")
    print("  python preview_force_spline.py")


if __name__ == "__main__":
    main()
