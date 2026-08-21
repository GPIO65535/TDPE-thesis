"""TDPE 论文 Section 3.1-3.4 仿真（六指标版）。

对 TDPE、SCR-TDPE、AE、SE、PE、DE 六个指标执行与 TDPE 论文
（Chaos Solitons and Fractals 209 (2026) 118558）Section 3 完全一致的
四组仿真：

    3.1 参数选择：Logistic 映射 R=3.7/3.8/3.9/4.0，网格密度 n=2..30
        （仅 TDPE / SCR-TDPE 有 n 参数）；
    3.2 长度敏感性：白噪声、蓝噪声，长度 400..5000 步长 200，50 样本；
    3.3 复杂度一致性：MIX(p) p=0.01..0.99、AR(1) phi=0..1、Chirp，
        37 个 2048 点样本；
    3.4 噪声鲁棒性：MIX(0.1/0.3/0.5)+高斯白噪声，SNR 10..-10 dB，50 样本。

信号生成函数复用 ``reproduce_section3_simulations.py``（TDPE-only 原脚本
保持不变），对比熵实现来自 ``comparison_entropies.py``。输出写入
``section3_results/``，CSV 均为长表（含 metric 列）。

用法：
    python -X utf8 .\\reproduce_section3_all_metrics.py
    python -X utf8 .\\reproduce_section3_all_metrics.py --only 3.1 --n-jobs 8
    python -X utf8 .\\reproduce_section3_all_metrics.py --smoke   # 2 样本快速验证
"""

from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from comparison_entropies import make_metric_functions  # noqa: E402
from reproduce_section3_simulations import (  # noqa: E402
    SAMPLE_LENGTH,
    add_gaussian_noise,
    ar1_sample,
    blue_noise_samples,
    chirp_signal,
    logistic_samples,
    mix_sample,
    sliding_windows,
    white_noise_samples,
)
from scr_tdpe_unified import scr_tdpe, tdpe  # noqa: E402


RNG_SEED = 20260709
LOGISTIC_R_VALUES = [3.7, 3.8, 3.9, 4.0]
GRID_RANGE = range(2, 31)
LENGTHS = range(400, 5001, 200)
MIX_P_VALUES = [0.1, 0.3, 0.5]
SNR_VALUES = [10, 5, 0, -5, -10]
P_LINSPACE = np.linspace(0.01, 0.99, 37)
PHI_LINSPACE = np.linspace(0.0, 1.0, 37)


def metric_functions(grid_density: int = 15) -> dict[str, callable]:
    """六个指标的 {名称: fn(signal)->float}。"""
    return make_metric_functions(grid_density=grid_density)


def grid_metric(name: str, grid: int) -> callable:
    """3.1 专用的按网格密度构造的 TDPE / SCR-TDPE 函数。"""
    if name == "TDPE":
        return partial(tdpe, grid_density=grid)
    if name == "SCR-TDPE":
        return partial(scr_tdpe, grid_density=grid)
    raise ValueError(f"unknown grid metric {name!r}")


def save_csv(data: pd.DataFrame, output_dir: Path, name: str) -> None:
    data.to_csv(output_dir / name, index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# 3.1 参数选择（Logistic 映射 + 网格密度扫描）
# ---------------------------------------------------------------------------

def _grid_sweep_task(r_value: float, sample_count: int) -> list[dict]:
    samples = logistic_samples(r_value, sample_count=sample_count)
    rows = []
    for grid in GRID_RANGE:
        for name in ("TDPE", "SCR-TDPE"):
            fn = grid_metric(name, grid)
            values = np.asarray([fn(sample) for sample in samples])
            rows.append(
                {
                    "metric": name,
                    "R": r_value,
                    "grid_density": int(grid),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=0)),
                }
            )
    return rows


def run_section3_1(output_dir: Path, sample_count: int, n_jobs: int) -> pd.DataFrame:
    rows = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_grid_sweep_task)(r_value, sample_count)
        for r_value in LOGISTIC_R_VALUES
    )
    data = pd.DataFrame([row for part in rows for row in part])
    save_csv(data, output_dir, "section3_1_grid_density_sweep.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=140)
    for ax, metric_name in zip(axes, ("TDPE", "SCR-TDPE")):
        part = data[data["metric"] == metric_name]
        for r_value in LOGISTIC_R_VALUES:
            sub = part[part["R"] == r_value].sort_values("grid_density")
            ax.plot(sub["grid_density"], sub["mean"], marker="o",
                    linewidth=1.4, markersize=2.6, label=f"R={r_value}")
            ax.fill_between(sub["grid_density"],
                            sub["mean"] - sub["std"],
                            sub["mean"] + sub["std"], alpha=0.10)
        ax.set_title(f"{metric_name} vs grid density n")
        ax.set_xlabel("Grid density n")
        ax.set_ylabel("Entropy")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "section3_1_grid_density.png")
    plt.close(fig)
    return data


# ---------------------------------------------------------------------------
# 3.2 长度敏感性
# ---------------------------------------------------------------------------

def _length_task(
    length: int,
    noise_type: str,
    sample_count: int,
    rng_seed: int,
    metrics: dict[str, callable],
) -> dict:
    rng = np.random.default_rng(rng_seed)
    factory = white_noise_samples if noise_type == "white" else blue_noise_samples
    samples = factory(length, sample_count, rng)
    out = {"length": int(length), "noise_type": noise_type}
    for metric_name, fn in metrics.items():
        values = np.asarray([fn(sample) for sample in samples])
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        out[metric_name + "_mean"] = mean
        out[metric_name + "_std"] = std
        out[metric_name + "_cv"] = std / mean if mean != 0.0 else np.nan
    return out


def run_section3_2(
    output_dir: Path,
    sample_count: int,
    n_jobs: int,
    seed: int,
) -> pd.DataFrame:
    metrics = metric_functions()
    tasks = []
    for length in LENGTHS:
        for noise_idx, noise_type in enumerate(["white", "blue"]):
            tasks.append(
                (length, noise_type, sample_count,
                 seed + 1000 * noise_idx + (length - 400) // 200, metrics)
            )
    results = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_length_task)(*task) for task in tasks
    )

    rows = []
    for record in results:
        for metric_name in metrics:
            rows.append(
                {
                    "metric": metric_name,
                    "noise_type": record["noise_type"],
                    "length": record["length"],
                    "mean": record[metric_name + "_mean"],
                    "std": record[metric_name + "_std"],
                    "cv": record[metric_name + "_cv"],
                }
            )
    data = pd.DataFrame(rows)
    save_csv(data, output_dir, "section3_2_length_sensitivity.csv")

    metric_names = list(metrics)
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 7.4), dpi=140)
    for ax, metric_name in zip(axes.ravel(), metric_names):
        part = data[data["metric"] == metric_name]
        for noise_type in ["white", "blue"]:
            sub = part[part["noise_type"] == noise_type].sort_values("length")
            ax.plot(sub["length"], sub["mean"], marker="o", linewidth=1.4,
                    markersize=2.6, label=noise_type)
            ax.fill_between(sub["length"], sub["mean"] - sub["std"],
                            sub["mean"] + sub["std"], alpha=0.10)
        ax.set_title(metric_name)
        ax.set_xlabel("Signal length")
        ax.set_ylabel("Entropy")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
        ax.legend(fontsize=8)
    fig.suptitle("Length sensitivity (mean ± std)", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "section3_2_length_sensitivity.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 7.4), dpi=140)
    for ax, metric_name in zip(axes.ravel(), metric_names):
        part = data[data["metric"] == metric_name]
        for noise_type in ["white", "blue"]:
            sub = part[part["noise_type"] == noise_type].sort_values("length")
            ax.plot(sub["length"], sub["cv"], marker="o", linewidth=1.4,
                    markersize=2.6, label=noise_type)
        ax.set_title(f"{metric_name} CV")
        ax.set_xlabel("Signal length")
        ax.set_ylabel("CV")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
        ax.legend(fontsize=8)
    fig.suptitle("Coefficient of variation", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "section3_2_cv.png")
    plt.close(fig)
    return data


# ---------------------------------------------------------------------------
# 3.3 复杂度一致性
# ---------------------------------------------------------------------------

def _consistency_samples(rng: np.random.Generator) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """生成 MIX / AR(1) / Chirp 各 37 个样本及其参数标签。"""
    mix_parameters = np.empty(37, dtype=float)
    mix_values = np.empty((37, SAMPLE_LENGTH), dtype=float)
    for index, p_value in enumerate(P_LINSPACE):
        mix_parameters[index] = p_value
        mix_values[index] = mix_sample(p_value, SAMPLE_LENGTH, rng)

    ar_parameters = np.empty(37, dtype=float)
    ar_values = np.empty((37, SAMPLE_LENGTH), dtype=float)
    for index, phi in enumerate(PHI_LINSPACE):
        ar_parameters[index] = phi
        ar_values[index] = ar1_sample(phi, SAMPLE_LENGTH, rng)

    chirp_windows = sliding_windows(chirp_signal(20480), window_size=SAMPLE_LENGTH, step=512)
    return {
        "MIX": (mix_values, mix_parameters),
        "AR1": (ar_values, ar_parameters),
        "Chirp": (chirp_windows, np.arange(1, chirp_windows.shape[0] + 1)),
    }


def run_section3_3(output_dir: Path, rng_seed: int) -> pd.DataFrame:
    metrics = metric_functions()
    rng = np.random.default_rng(rng_seed)
    collections = _consistency_samples(rng)

    rows = []
    for signal_type, (values, parameters) in collections.items():
        for sample_index in range(values.shape[0]):
            for metric_name, fn in metrics.items():
                rows.append(
                    {
                        "signal_type": signal_type,
                        "sample_index": int(sample_index + 1),
                        "parameter": float(parameters[sample_index]),
                        "metric": metric_name,
                        "value": float(fn(values[sample_index])),
                    }
                )
    data = pd.DataFrame(rows)
    save_csv(data, output_dir, "section3_3_complexity_consistency.csv")

    metric_names = list(metrics)
    for signal_type, filename in [
        ("MIX", "section3_3_mix.png"),
        ("AR1", "section3_3_ar1.png"),
        ("Chirp", "section3_3_chirp.png"),
    ]:
        part = data[data["signal_type"] == signal_type]
        fig, axes = plt.subplots(2, 3, figsize=(15.0, 7.4), dpi=140)
        for ax, metric_name in zip(axes.ravel(), metric_names):
            sub = part[part["metric"] == metric_name].sort_values("sample_index")
            ax.plot(sub["sample_index"], sub["value"], marker="o",
                    linewidth=1.3, markersize=2.4)
            ax.set_title(metric_name)
            ax.set_xlabel("Sample index")
            ax.set_ylabel("Entropy")
            ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
        fig.suptitle(f"Section 3.3 {signal_type} complexity consistency", fontsize=13)
        fig.tight_layout()
        fig.savefig(output_dir / filename)
        plt.close(fig)
    return data


# ---------------------------------------------------------------------------
# 3.4 噪声鲁棒性
# ---------------------------------------------------------------------------

def _noise_task(
    p_value: float,
    snr_db: int,
    sample_count: int,
    rng_seed: int,
    metrics: dict[str, callable],
) -> dict:
    rng = np.random.default_rng(rng_seed)
    out = {"mix_p": p_value, "snr_db": snr_db}
    for metric_name, fn in metrics.items():
        values = []
        for _ in range(sample_count):
            clean = mix_sample(p_value, SAMPLE_LENGTH, rng)
            noisy = add_gaussian_noise(clean, snr_db, rng)
            values.append(fn(noisy))
        values = np.asarray(values)
        out[metric_name + "_mean"] = float(values.mean())
        out[metric_name + "_std"] = float(values.std(ddof=0))
    return out


def run_section3_4(
    output_dir: Path,
    sample_count: int,
    n_jobs: int,
    seed: int,
) -> pd.DataFrame:
    metrics = metric_functions()
    tasks = []
    task_index = 0
    for p_value in MIX_P_VALUES:
        for snr_db in SNR_VALUES:
            tasks.append((p_value, snr_db, sample_count, seed + task_index, metrics))
            task_index += 1
    results = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_noise_task)(*task) for task in tasks
    )

    rows = []
    for record in results:
        for metric_name in metrics:
            rows.append(
                {
                    "metric": metric_name,
                    "mix_p": record["mix_p"],
                    "snr_db": record["snr_db"],
                    "mean": record[metric_name + "_mean"],
                    "std": record[metric_name + "_std"],
                }
            )
    data = pd.DataFrame(rows)
    save_csv(data, output_dir, "section3_4_noise_robustness.csv")

    metric_names = list(metrics)
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 7.4), dpi=140)
    for ax, metric_name in zip(axes.ravel(), metric_names):
        part = data[data["metric"] == metric_name]
        for p_value in MIX_P_VALUES:
            sub = part[part["mix_p"] == p_value].sort_values("snr_db", ascending=False)
            ax.plot(sub["snr_db"], sub["mean"], marker="o", linewidth=1.4,
                    markersize=2.6, label=f"MIX({p_value})")
            ax.fill_between(sub["snr_db"], sub["mean"] - sub["std"],
                            sub["mean"] + sub["std"], alpha=0.10)
        ax.set_title(metric_name)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("Entropy")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
        ax.legend(fontsize=8)
    fig.suptitle("Noise robustness (mean ± std)", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "section3_4_noise_robustness.png")
    plt.close(fig)
    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce TDPE paper Section 3.1-3.4 for six entropy metrics."
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "section3_results")
    parser.add_argument("--sample-count", type=int, default=50,
                        help="Paper uses 50 independent samples.")
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--only", choices=["all", "3.1", "3.2", "3.3", "3.4"], default="all")
    parser.add_argument("--smoke", action="store_true",
                        help="Quick validation with 2 samples per condition.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sample_count = 2 if args.smoke else args.sample_count
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Sample count: {sample_count}, n_jobs: {args.n_jobs}, seed: {args.seed}")

    if args.only in {"all", "3.1"}:
        print("Running Section 3.1 parameter selection...")
        run_section3_1(args.output_dir, sample_count, args.n_jobs)
    if args.only in {"all", "3.2"}:
        print("Running Section 3.2 length sensitivity...")
        run_section3_2(args.output_dir, sample_count, args.n_jobs, args.seed)
    if args.only in {"all", "3.3"}:
        print("Running Section 3.3 complexity consistency...")
        run_section3_3(args.output_dir, args.seed)
    if args.only in {"all", "3.4"}:
        print("Running Section 3.4 noise robustness...")
        run_section3_4(args.output_dir, sample_count, args.n_jobs, args.seed)

    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
