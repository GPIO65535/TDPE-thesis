from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from prepare_datasets import TDPE_GRID_DENSITY, tdpe  # noqa: E402


SAMPLE_LENGTH = 2048
RNG_SEED = 20260709


def logistic_samples(
    r_value: float,
    sample_count: int = 50,
    sample_length: int = SAMPLE_LENGTH,
    discard: int = 300,
    initial: float = 0.1,
) -> np.ndarray:
    total = discard + sample_count * sample_length
    values = np.empty(total, dtype=float)
    x = initial
    for i in range(total):
        x = r_value * x * (1.0 - x)
        values[i] = x
    usable = values[discard:]
    return usable.reshape(sample_count, sample_length)


def tdpe_grid_sweep(samples: np.ndarray, grid_values: list[int] | range) -> pd.DataFrame:
    rows = []
    for grid_density in grid_values:
        values = np.array([tdpe(sample, grid_density=grid_density) for sample in samples])
        rows.append(
            {
                "grid_density": int(grid_density),
                "mean_tdpe": float(values.mean()),
                "std_tdpe": float(values.std(ddof=0)),
            }
        )
    return pd.DataFrame(rows)


def white_noise_samples(
    length: int,
    sample_count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    return rng.normal(0.0, 1.0, size=(sample_count, length))


def blue_noise_samples(
    length: int,
    sample_count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    samples = []
    freqs = np.fft.rfftfreq(length)
    weights = np.sqrt(freqs)
    weights[0] = 0.0
    for _ in range(sample_count):
        phases = rng.uniform(0.0, 2.0 * np.pi, size=freqs.size)
        spectrum = weights * np.exp(1j * phases)
        sample = np.fft.irfft(spectrum, n=length)
        std = sample.std()
        if std > 0:
            sample = (sample - sample.mean()) / std
        samples.append(sample)
    return np.asarray(samples)


def mix_sample(p_value: float, length: int, rng: np.random.Generator) -> np.ndarray:
    k = np.arange(length)
    periodic = np.sqrt(2.0) * np.sin(2.0 * np.pi * k / 12.0)
    random_part = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=length)
    choose_random = rng.random(length) < p_value
    return np.where(choose_random, random_part, periodic)


def ar1_sample(phi: float, length: int, rng: np.random.Generator) -> np.ndarray:
    eps = rng.normal(0.0, 1.0, size=length)
    values = np.empty(length, dtype=float)
    values[0] = eps[0]
    for i in range(1, length):
        values[i] = phi * values[i - 1] + eps[i]
    return values


def chirp_signal(length: int, f0: float = 100.0, f1: float = 1500.0, fs: float = 4096.0) -> np.ndarray:
    t = np.arange(length) / fs
    duration = length / fs
    rate = (f1 - f0) / duration
    phase = 2.0 * np.pi * (f0 * t + 0.5 * rate * t * t)
    return np.sin(phase)


def sliding_windows(signal: np.ndarray, window_size: int = SAMPLE_LENGTH, step: int = 512) -> np.ndarray:
    signal = np.asarray(signal, dtype=float).reshape(-1)
    starts = range(0, signal.size - window_size + 1, step)
    return np.asarray([signal[start : start + window_size] for start in starts])


def add_gaussian_noise(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    signal = np.asarray(signal, dtype=float)
    signal_power = np.mean(signal * signal)
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=signal.shape)
    return signal + noise


def plot_line_with_band(
    data: pd.DataFrame,
    x: str,
    y: str,
    band: str,
    group: str,
    output_path: Path,
    title: str,
    xlabel: str,
    ylabel: str = "TDPE",
) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=140)
    for label, part in data.groupby(group, sort=False):
        part = part.sort_values(x)
        xs = part[x].to_numpy(dtype=float)
        mean = part[y].to_numpy(dtype=float)
        std = part[band].to_numpy(dtype=float)
        ax.plot(xs, mean, marker="o", linewidth=1.6, markersize=3.5, label=str(label))
        ax.fill_between(xs, mean - std, mean + std, alpha=0.12)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def run_section3_1(output_dir: Path, sample_count: int) -> pd.DataFrame:
    rows = []
    for r_value in [3.7, 3.8, 3.9, 4.0]:
        samples = logistic_samples(r_value, sample_count=sample_count)
        result = tdpe_grid_sweep(samples, range(2, 31))
        result.insert(0, "R", r_value)
        rows.append(result)
    data = pd.concat(rows, ignore_index=True)
    data.to_csv(output_dir / "section3_1_logistic_grid_density.csv", index=False, encoding="utf-8-sig")
    plot_line_with_band(
        data,
        x="grid_density",
        y="mean_tdpe",
        band="std_tdpe",
        group="R",
        output_path=output_dir / "section3_1_logistic_grid_density.png",
        title="Section 3.1 Logistic map parameter selection",
        xlabel="Grid density n",
    )
    return data


def run_section3_2(output_dir: Path, sample_count: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for length in range(400, 5001, 200):
        for noise_type, factory in [
            ("white", white_noise_samples),
            ("blue", blue_noise_samples),
        ]:
            samples = factory(length, sample_count, rng)
            values = np.array([tdpe(sample, grid_density=TDPE_GRID_DENSITY) for sample in samples])
            mean = float(values.mean())
            std = float(values.std(ddof=0))
            rows.append(
                {
                    "noise_type": noise_type,
                    "length": length,
                    "mean_tdpe": mean,
                    "std_tdpe": std,
                    "cv": std / mean if mean != 0.0 else np.nan,
                }
            )
    data = pd.DataFrame(rows)
    data.to_csv(output_dir / "section3_2_length_sensitivity.csv", index=False, encoding="utf-8-sig")
    plot_line_with_band(
        data,
        x="length",
        y="mean_tdpe",
        band="std_tdpe",
        group="noise_type",
        output_path=output_dir / "section3_2_length_sensitivity.png",
        title="Section 3.2 Length sensitivity",
        xlabel="Signal length",
    )
    plot_line_with_band(
        data.assign(zero_std=0.0),
        x="length",
        y="cv",
        band="zero_std",
        group="noise_type",
        output_path=output_dir / "section3_2_cv.png",
        title="Section 3.2 Coefficient of variation",
        xlabel="Signal length",
        ylabel="CV",
    )
    return data


def run_section3_3(output_dir: Path, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    p_values = np.linspace(0.01, 0.99, 37)
    for index, p_value in enumerate(p_values, start=1):
        rows.append(
            {
                "signal_type": "MIX",
                "sample_index": index,
                "parameter": p_value,
                "tdpe": tdpe(mix_sample(p_value, SAMPLE_LENGTH, rng), TDPE_GRID_DENSITY),
            }
        )

    phi_values = np.linspace(0.0, 1.0, 37)
    for index, phi in enumerate(phi_values, start=1):
        rows.append(
            {
                "signal_type": "AR1",
                "sample_index": index,
                "parameter": phi,
                "tdpe": tdpe(ar1_sample(phi, SAMPLE_LENGTH, rng), TDPE_GRID_DENSITY),
            }
        )

    chirp_windows = sliding_windows(chirp_signal(20480), window_size=SAMPLE_LENGTH, step=512)
    for index, sample in enumerate(chirp_windows, start=1):
        rows.append(
            {
                "signal_type": "Chirp",
                "sample_index": index,
                "parameter": index,
                "tdpe": tdpe(sample, TDPE_GRID_DENSITY),
            }
        )

    data = pd.DataFrame(rows)
    data.to_csv(output_dir / "section3_3_complexity_consistency.csv", index=False, encoding="utf-8-sig")
    for signal_type, filename in [
        ("MIX", "section3_3_mix.png"),
        ("AR1", "section3_3_ar1.png"),
        ("Chirp", "section3_3_chirp.png"),
    ]:
        part = data[data["signal_type"] == signal_type]
        fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=140)
        ax.plot(part["sample_index"], part["tdpe"], marker="o", linewidth=1.6, markersize=3.5)
        ax.set_title(f"Section 3.3 {signal_type} complexity consistency")
        ax.set_xlabel("Sample index")
        ax.set_ylabel("TDPE")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
        fig.tight_layout()
        fig.savefig(output_dir / filename)
        plt.close(fig)
    return data


def run_section3_4(output_dir: Path, sample_count: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for p_value in [0.1, 0.3, 0.5]:
        for snr_db in [10, 5, 0, -5, -10]:
            values = []
            for _ in range(sample_count):
                clean = mix_sample(p_value, SAMPLE_LENGTH, rng)
                noisy = add_gaussian_noise(clean, snr_db, rng)
                values.append(tdpe(noisy, TDPE_GRID_DENSITY))
            values = np.asarray(values)
            rows.append(
                {
                    "mix_p": p_value,
                    "snr_db": snr_db,
                    "mean_tdpe": float(values.mean()),
                    "std_tdpe": float(values.std(ddof=0)),
                }
            )
    data = pd.DataFrame(rows)
    data.to_csv(output_dir / "section3_4_noise_robustness.csv", index=False, encoding="utf-8-sig")
    plot_line_with_band(
        data,
        x="snr_db",
        y="mean_tdpe",
        band="std_tdpe",
        group="mix_p",
        output_path=output_dir / "section3_4_noise_robustness.png",
        title="Section 3.4 Noise robustness",
        xlabel="SNR (dB)",
    )
    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce TDPE-only simulations in paper Section 3.1-3.4.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "section3_results")
    parser.add_argument("--sample-count", type=int, default=50, help="Paper uses 50 independent samples.")
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    parser.add_argument("--only", choices=["all", "3.1", "3.2", "3.3", "3.4"], default="all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    if args.only in {"all", "3.1"}:
        print("Running Section 3.1 parameter selection...")
        run_section3_1(args.output_dir, sample_count=args.sample_count)
    if args.only in {"all", "3.2"}:
        print("Running Section 3.2 length sensitivity...")
        run_section3_2(args.output_dir, sample_count=args.sample_count, rng=rng)
    if args.only in {"all", "3.3"}:
        print("Running Section 3.3 complexity consistency...")
        run_section3_3(args.output_dir, rng=rng)
    if args.only in {"all", "3.4"}:
        print("Running Section 3.4 noise robustness...")
        run_section3_4(args.output_dir, sample_count=args.sample_count, rng=rng)

    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
