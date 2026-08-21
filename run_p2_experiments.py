"""P2 experiments: six-metric t-SNE and advanced-entropy diagnosis.

This additive runner consumes the existing HUST/SEU segments and TDPE/SCR-TDPE
features. It leaves the TDPE preprocessing and SCR-TDPE V1 implementation
untouched.

The advanced metrics follow the TDPE paper's Table 4 settings:
CRSDE(m=4), LDE(m=4,c=6), EDE(m=4,c=6), and FDivE(m=4,c=100).
Their feature rows are computed at scales 1..10 and evaluated with the same
KNN protocol as Cases 1 and 2.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from comparison_entropies import (
    approximate_entropy,
    dispersion_entropy,
    permutation_entropy,
    sample_entropy,
)
from scr_tdpe_unified import coarse_grain


ALL_METRICS = ("TDPE", "AE", "SE", "PE", "DE", "SCR-TDPE")
ADVANCED_METRICS = ("CRSDE", "LDE", "EDE", "FDivE")
CASE3_METRICS = ("TDPE",) + ADVANCED_METRICS
COMPARISON_METRICS = ("AE", "SE", "PE", "DE")


def _entropy(probabilities: np.ndarray, state_count: int | None = None) -> float:
    values = np.asarray(probabilities, dtype=float)
    values = values[np.isfinite(values) & (values > 0.0)]
    if values.size == 0:
        return 0.0
    values = values / values.sum()
    denominator = np.log(float(state_count if state_count is not None else values.size))
    if denominator <= 0.0:
        return 0.0
    return float(-np.sum(values * np.log(values)) / denominator)


def _symbols(signal: np.ndarray, c: int) -> np.ndarray:
    from scipy.special import ndtr

    signal = np.asarray(signal, dtype=float).reshape(-1)
    std = float(np.std(signal))
    if std <= 0.0 or signal.size == 0:
        return np.zeros(signal.size, dtype=np.int64)
    mapped = ndtr((signal - float(np.mean(signal))) / std)
    return np.clip(np.floor(mapped * c), 0, c - 1).astype(np.int64)


def _pattern_ids(symbols: np.ndarray, m: int, c: int) -> np.ndarray:
    symbols = np.asarray(symbols, dtype=np.int64).reshape(-1)
    if symbols.size < m:
        return np.empty(0, dtype=np.int64)
    windows = np.lib.stride_tricks.sliding_window_view(symbols, m)
    powers = c ** np.arange(m - 1, -1, -1, dtype=np.int64)
    return np.asarray(windows @ powers, dtype=np.int64)


def _crsde(signal: np.ndarray, m: int = 4, c: int = 6) -> float:
    """Cumulative-residual symbolic dispersion entropy."""
    ids = _pattern_ids(_symbols(signal, c), m, c)
    if ids.size == 0:
        return 0.0
    counts = np.bincount(ids, minlength=c**m).astype(float)
    probabilities = counts / counts.sum()
    # Symbolic dispersion probabilities are ordered from common to rare before
    # the cumulative-residual transform, matching the SCR/CSDEn construction.
    probabilities = np.sort(probabilities[probabilities > 0.0])[::-1]
    residual = 1.0 - np.cumsum(probabilities)
    residual = residual[residual > 0.0]
    if residual.size == 0:
        return 0.0
    q = residual / residual.sum()
    return _entropy(q, state_count=c**m)


def _lde(signal: np.ndarray, m: int = 4, c: int = 6) -> float:
    """Link dispersion entropy over adjacent symbolic dispersion patterns."""
    ids = _pattern_ids(_symbols(signal, c), m, c)
    if ids.size < 2:
        return 0.0
    states = c**m
    links = ids[:-1] * states + ids[1:]
    _, counts = np.unique(links, return_counts=True)
    return _entropy(counts.astype(float), state_count=states * states)


def _ede(signal: np.ndarray, m: int = 4, c: int = 6) -> float:
    """Extended dispersion entropy with amplitude-weighted pattern masses."""
    signal = np.asarray(signal, dtype=float).reshape(-1)
    ids = _pattern_ids(_symbols(signal, c), m, c)
    if ids.size == 0:
        return 0.0
    std = float(np.std(signal))
    if std <= 0.0:
        return 0.0
    windows = np.lib.stride_tricks.sliding_window_view(signal, m)
    amplitude_weight = 1.0 + np.mean(
        np.abs((windows - float(np.mean(signal))) / std), axis=1
    )
    weighted = np.bincount(
        ids, weights=amplitude_weight, minlength=c**m
    ).astype(float)
    return _entropy(weighted, state_count=c**m)


def _fdiv_e(signal: np.ndarray, m: int = 4, c: int = 100) -> float:
    """Fuzzy diversity entropy using c fuzzy-diversity bins."""
    signal = np.asarray(signal, dtype=float).reshape(-1)
    if signal.size < m:
        return 0.0
    windows = np.lib.stride_tricks.sliding_window_view(signal, m)
    # A deterministic evenly spaced subset keeps the fuzzy pair calculation
    # bounded while preserving the paper's m=4,c=100 setting.
    if windows.shape[0] > 256:
        indices = np.linspace(0, windows.shape[0] - 1, 256, dtype=int)
        windows = windows[indices]
    std = float(np.std(signal))
    if std <= 0.0:
        return 0.0
    windows = (windows - float(np.mean(signal))) / std
    pairwise = np.max(
        np.abs(windows[:, None, :] - windows[None, :, :]), axis=2
    )
    np.fill_diagonal(pairwise, np.inf)
    bandwidth = 1.0 / np.sqrt(float(c))
    similarity = np.exp(-((pairwise / bandwidth) ** 2))
    diversity = 1.0 - np.mean(similarity, axis=1)
    histogram, _ = np.histogram(
        np.clip(diversity, 0.0, 1.0), bins=c, range=(0.0, 1.0)
    )
    return _entropy(histogram.astype(float), state_count=c)


def compute_metric_row(
    signal: np.ndarray,
    max_scale: int = 10,
) -> dict[str, np.ndarray]:
    """Compute the four Table-4 advanced metrics at scales 1..max_scale."""
    values = {name: [] for name in ADVANCED_METRICS}
    for scale in range(1, max_scale + 1):
        scaled = coarse_grain(signal, scale)
        values["CRSDE"].append(_crsde(scaled))
        values["LDE"].append(_lde(scaled))
        values["EDE"].append(_ede(scaled))
        values["FDivE"].append(_fdiv_e(scaled))
    return {name: np.asarray(row, dtype=float) for name, row in values.items()}


def compute_comparison_row(
    signal: np.ndarray,
    max_scale: int = 10,
) -> dict[str, np.ndarray]:
    """Compute AE/SE/PE/DE at scales 1..max_scale."""
    values = {name: [] for name in COMPARISON_METRICS}
    for scale in range(1, max_scale + 1):
        scaled = coarse_grain(signal, scale)
        values["AE"].append(approximate_entropy(scaled))
        values["SE"].append(sample_entropy(scaled))
        values["PE"].append(permutation_entropy(scaled))
        values["DE"].append(dispersion_entropy(scaled))
    return {name: np.asarray(row, dtype=float) for name, row in values.items()}


def _non_tdpe_row(signal: np.ndarray, max_scale: int) -> dict[str, np.ndarray]:
    result = compute_comparison_row(signal, max_scale)
    result.update(compute_metric_row(signal, max_scale))
    return result


def compute_non_tdpe_features(
    segments: np.ndarray,
    max_scale: int = 10,
    n_jobs: int = 8,
) -> dict[str, np.ndarray]:
    """Compute comparison and advanced feature matrices for all segments."""
    segments = np.asarray(segments, dtype=float)
    rows = joblib.Parallel(
        n_jobs=n_jobs,
        batch_size=4,
        prefer="processes",
    )(
        joblib.delayed(_non_tdpe_row)(segment, max_scale)
        for segment in segments
    )
    return {
        name: np.vstack([row[name] for row in rows])
        for name in (*COMPARISON_METRICS, *ADVANCED_METRICS)
    }


def load_segments_and_labels(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        required = {"X", "y", "labels"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"{path} missing fields: {sorted(missing)}")
        segments = np.asarray(data["X"], dtype=float)
        y = np.asarray(data["y"], dtype=int)
        labels = np.asarray(data["labels"])
    if segments.ndim != 2 or segments.shape[0] != y.size:
        raise ValueError(f"invalid segment shapes in {path}")
    return segments, y, labels


def load_feature_matrix(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        X = np.asarray(data["X"], dtype=float)
        y = np.asarray(data["y"], dtype=int)
        labels = np.asarray(data["labels"])
    if X.ndim != 2 or X.shape[0] != y.size or not np.isfinite(X).all():
        raise ValueError(f"invalid feature file {path}")
    return X, y, labels


def summarize_accuracies(accuracies: list[float]) -> dict[str, float]:
    values = np.asarray(accuracies, dtype=float) * 100.0
    return {
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "standard_deviation": float(values.std(ddof=0)),
        "minimum": float(values.min()),
    }


def repeated_knn(
    X: np.ndarray,
    y: np.ndarray,
    repeats: int = 30,
    neighbors: int = 1,
    test_size: float = 0.5,
    seed: int = 42,
) -> tuple[dict[str, float], list[float]]:
    accuracies = []
    for offset in range(repeats):
        current_seed = seed + offset
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=current_seed, stratify=y
        )
        model = KNeighborsClassifier(n_neighbors=neighbors, metric="euclidean")
        model.fit(X_train, y_train)
        accuracies.append(float(accuracy_score(y_test, model.predict(X_test))))
    return summarize_accuracies(accuracies), accuracies


def save_feature_bundle(
    path: Path,
    features: dict[str, np.ndarray],
    y: np.ndarray,
    labels: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, y=y, labels=labels, **features)


def save_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def save_knn_table(
    path: Path,
    dataset: str,
    summaries: dict[str, dict[str, float]],
    repeats: int,
    seed: int,
) -> None:
    header = [
        "Dataset", "Method", "Maximum", "Mean", "Standard deviation",
        "Minimum", "Repeats", "K", "Test size", "Seed",
    ]
    rows = []
    for method, summary in summaries.items():
        rows.append(
            [
                dataset,
                method,
                f"{summary['maximum']:.2f}%",
                f"{summary['mean']:.2f}%",
                f"{summary['standard_deviation']:.2f}%",
                f"{summary['minimum']:.2f}%",
                repeats,
                1,
                0.5,
                seed,
            ]
        )
    save_csv(path, header, rows)


def save_coordinates(
    path: Path,
    coordinates: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
) -> None:
    rows = [
        [float(point[0]), float(point[1]), int(label_id), str(labels[int(label_id)])]
        for point, label_id in zip(coordinates, y)
    ]
    save_csv(path, ["x", "y", "label_id", "label"], rows)


def compute_tsne(X: np.ndarray, seed: int, perplexity: float) -> np.ndarray:
    X_scaled = StandardScaler().fit_transform(np.asarray(X, dtype=float))
    effective = min(float(perplexity), max(2.0, (X_scaled.shape[0] - 1) / 3.0))
    return TSNE(
        n_components=2,
        perplexity=effective,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(X_scaled)


def plot_multi_metric_tsne(
    path: Path,
    dataset: str,
    features: dict[str, np.ndarray],
    y: np.ndarray,
    labels: np.ndarray,
    results_dir: Path,
    seed: int,
    perplexity: float,
) -> None:
    markers = ["*", "^", "o", "D", "s", "P", "X", "v", "+", "<"]
    colors = [
        "#e15759", "#59a14f", "#4e79a7", "#4ec7d9", "#c49a42",
        "#af7aa1", "#f28e2b", "#76b7b2", "#9c755f", "#edc949",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.4), dpi=180)
    for ax, method in zip(axes.ravel(), ALL_METRICS):
        coordinates = compute_tsne(features[method], seed, perplexity)
        save_coordinates(
            results_dir / f"{dataset}_{method.lower().replace('-', '_')}_tsne_coordinates.csv",
            coordinates,
            y,
            labels,
        )
        for index, label in enumerate(labels):
            mask = y == index
            marker = markers[index % len(markers)]
            color = colors[index % len(colors)]
            ax.scatter(
                coordinates[mask, 0],
                coordinates[mask, 1],
                s=10,
                marker=marker,
                linewidths=0.45,
                edgecolors=color,
                facecolors="none" if marker in ["o", "s", "D"] else color,
                alpha=0.85,
                label=str(label),
            )
        ax.set_title(method)
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.35)
        ax.tick_params(direction="in", top=True, right=True, labelsize=7)
    handles, legend_labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=min(5, len(labels)), fontsize=8)
    fig.suptitle(
        f"{dataset.upper()} six-metric feature visualization (standardized 10-D features)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_case3(
    path: Path,
    summaries: dict[str, dict[str, dict[str, float]]],
) -> None:
    methods = list(CASE3_METRICS)
    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=220, sharey=True)
    for ax, dataset in zip(axes, ("hust", "seu")):
        means = [summaries[dataset][m]["mean"] for m in methods]
        stds = [summaries[dataset][m]["standard_deviation"] for m in methods]
        bars = ax.bar(
            x, means, yerr=stds, capsize=3,
            color=["#4e79a7", "#e15759", "#59a14f", "#f28e2b", "#af7aa1"],
            edgecolor="#243b53",
        )
        ax.set_xticks(x, methods, rotation=20)
        ax.set_title(dataset.upper())
        ax.set_xlabel("Entropy feature")
        ax.set_ylim(0.0, 100.0)
        ax.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.45)
        for bar, mean in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(99.0, mean + 1.0),
                f"{mean:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    axes[0].set_ylabel("KNN accuracy (%)")
    fig.suptitle("Case 3 advanced entropy comparison (mean ± std, 30 splits)", fontsize=13)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run_dataset(
    dataset: str,
    data_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    repeats: int,
    n_jobs: int,
    seed: int,
    perplexity: float,
    smoke: bool,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    segment_path = data_dir / f"{dataset}_segments.npz"
    segments, y, labels = load_segments_and_labels(segment_path)
    tdpe, tdpe_y, tdpe_labels = load_feature_matrix(
        data_dir / f"{dataset}_tdpe_features.npz"
    )
    scr, scr_y, scr_labels = load_feature_matrix(
        data_dir / f"{dataset}_scr_tdpe_features.npz"
    )
    if not np.array_equal(y, tdpe_y) or not np.array_equal(y, scr_y):
        raise ValueError(f"{dataset}: segment and feature labels differ")
    if not np.array_equal(labels, tdpe_labels) or not np.array_equal(labels, scr_labels):
        raise ValueError(f"{dataset}: label names differ")

    if smoke:
        segments = segments[:10]
        y = y[:10]
        tdpe = tdpe[:10]
        scr = scr[:10]
        repeats = 1

    non_tdpe = compute_non_tdpe_features(segments, max_scale=10, n_jobs=n_jobs)
    features = {"TDPE": tdpe, **non_tdpe, "SCR-TDPE": scr}
    save_feature_bundle(results_dir / f"{dataset}_p2_feature_bundle.npz", features, y, labels)
    save_csv(
        results_dir / f"{dataset}_p2_feature_shapes.csv",
        ["Dataset", "Metric", "Rows", "Columns", "Finite"],
        [
            [dataset, name, matrix.shape[0], matrix.shape[1], bool(np.isfinite(matrix).all())]
            for name, matrix in features.items()
        ],
    )

    summaries: dict[str, dict[str, float]] = {}
    for method in CASE3_METRICS:
        summaries[method], _ = repeated_knn(
            features[method], y, repeats=repeats, seed=seed
        )
    save_knn_table(
        results_dir / f"{dataset}_advanced_entropy_knn_table.csv",
        dataset,
        summaries,
        repeats,
        seed,
    )
    plot_multi_metric_tsne(
        figures_dir / f"{dataset}_six_metric_tsne.png",
        dataset,
        features,
        y,
        labels,
        results_dir,
        seed,
        perplexity,
    )
    print(f"{dataset.upper()} feature bundle: {results_dir / f'{dataset}_p2_feature_bundle.npz'}")
    for method in CASE3_METRICS:
        summary = summaries[method]
        print(
            f"{dataset} {method}-KNN: "
            f"Maximum={summary['maximum']:.2f}% "
            f"Mean={summary['mean']:.2f}% "
            f"Std={summary['standard_deviation']:.2f}% "
            f"Minimum={summary['minimum']:.2f}%"
        )
    return features, summaries


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run P2 SCR-TDPE experiments.")
    parser.add_argument("--datasets", nargs="+", choices=("hust", "seu"), default=("hust", "seu"))
    parser.add_argument("--data-dir", type=Path, default=Path("processed"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    all_summaries: dict[str, dict[str, dict[str, float]]] = {}
    for dataset in args.datasets:
        _, summaries = run_dataset(
            dataset=dataset,
            data_dir=args.data_dir,
            results_dir=args.results,
            figures_dir=args.figures,
            repeats=args.repeats,
            n_jobs=args.n_jobs,
            seed=args.seed,
            perplexity=args.perplexity,
            smoke=args.smoke,
        )
        all_summaries[dataset] = summaries
    if not args.smoke:
        plot_case3(
            args.figures / "advanced_entropy_case3_comparison.png",
            all_summaries,
        )
        rows = []
        for dataset, summaries in all_summaries.items():
            for method, summary in summaries.items():
                rows.append(
                    [
                        dataset,
                        method,
                        f"{summary['maximum']:.2f}%",
                        f"{summary['mean']:.2f}%",
                        f"{summary['standard_deviation']:.2f}%",
                        f"{summary['minimum']:.2f}%",
                        args.repeats,
                        1,
                        0.5,
                        args.seed,
                    ]
                )
        save_csv(
            args.results / "advanced_entropy_case3_summary.csv",
            [
                "Dataset", "Method", "Maximum", "Mean", "Standard deviation",
                "Minimum", "Repeats", "K", "Test size", "Seed",
            ],
            rows,
        )
        print(f"Case 3 figure: {args.figures / 'advanced_entropy_case3_comparison.png'}")
        print(f"Case 3 table: {args.results / 'advanced_entropy_case3_summary.csv'}")


if __name__ == "__main__":
    main()
