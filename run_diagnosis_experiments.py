"""P1 fault-diagnosis experiments for TDPE and SCR-TDPE.

The script deliberately consumes the already generated 10-D NPZ feature files.
It does not regenerate segments, probability matrices, TDPE, or SCR-TDPE.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


CLASSIFIER_NAMES = ("KNN", "BP", "ELM", "DT", "LDA", "RF")
METHOD_FILES = {
    "TDPE": "{dataset}_tdpe_features.npz",
    "SCR-TDPE": "{dataset}_scr_tdpe_features.npz",
}


class ExtremeLearningMachine:
    """Single-hidden-layer ELM with 100 sigmoid hidden neurons."""

    def __init__(self, hidden_neurons: int = 100, seed: int = 42) -> None:
        self.hidden_neurons = hidden_neurons
        self.seed = seed

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        clipped = np.clip(values, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ExtremeLearningMachine":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        rng = np.random.default_rng(self.seed)
        self.classes_ = np.unique(y)
        self.weights_ = rng.standard_normal((X.shape[1], self.hidden_neurons))
        self.bias_ = rng.standard_normal(self.hidden_neurons)
        hidden = self._sigmoid(X @ self.weights_ + self.bias_)
        targets = np.zeros((X.shape[0], self.classes_.size), dtype=float)
        for index, cls in enumerate(self.classes_):
            targets[:, index] = y == cls
        self.output_weights_ = np.linalg.pinv(hidden) @ targets
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        hidden = self._sigmoid(np.asarray(X, dtype=float) @ self.weights_ + self.bias_)
        indices = np.argmax(hidden @ self.output_weights_, axis=1)
        return self.classes_[indices]


def load_feature_file(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        required = {"X", "y", "labels"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"{path} missing fields: {sorted(missing)}")
        X = np.asarray(data["X"], dtype=float)
        y = np.asarray(data["y"], dtype=int)
        labels = np.asarray(data["labels"])
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError(f"invalid feature shapes in {path}: X={X.shape}, y={y.shape}")
    if not np.isfinite(X).all():
        raise ValueError(f"non-finite feature value in {path}")
    return X, y, labels


def make_classifier(name: str, seed: int, neighbors: int = 1):
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=neighbors, metric="euclidean")
    if name == "BP":
        return MLPClassifier(
            hidden_layer_sizes=(30,),
            activation="relu",
            max_iter=1000,
            random_state=seed,
            solver="adam",
        )
    if name == "ELM":
        return ExtremeLearningMachine(hidden_neurons=100, seed=seed)
    if name == "DT":
        return DecisionTreeClassifier(max_leaf_nodes=31, random_state=seed)
    if name == "LDA":
        return LinearDiscriminantAnalysis(solver="svd")
    if name == "RF":
        return RandomForestClassifier(n_estimators=30, random_state=seed, n_jobs=1)
    raise ValueError(f"unknown classifier: {name}")


def stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )


def confusion_for_split(
    model,
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.5,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size, seed)
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    labels = np.unique(y)
    matrix = confusion_matrix(y_test, predicted, labels=labels)
    return matrix, float(accuracy_score(y_test, predicted))


def repeated_classifier_scores(
    X: np.ndarray,
    y: np.ndarray,
    classifier_name: str,
    repeats: int,
    test_size: float,
    seed: int,
    neighbors: int,
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for offset in range(repeats):
        current_seed = seed + offset
        X_train, X_test, y_train, y_test = stratified_split(
            X, y, test_size, current_seed
        )
        model = make_classifier(classifier_name, current_seed, neighbors)
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        rows.append(
            {
                "classifier": classifier_name,
                "seed": current_seed,
                "accuracy": float(accuracy_score(y_test, predicted)),
                "train_size": int(X_train.shape[0]),
                "test_size": int(X_test.shape[0]),
            }
        )
    return rows


def summarize_rows(rows: list[dict[str, float | int | str]]) -> dict[str, float]:
    values = np.asarray([float(row["accuracy"]) for row in rows], dtype=float) * 100.0
    return {
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "standard_deviation": float(values.std(ddof=0)),
        "minimum": float(values.min()),
    }


def write_summary_csv(
    path: Path,
    dataset: str,
    method: str,
    classifier: str,
    rows: list[dict[str, float | int | str]],
    summary: dict[str, float],
    repeats: int,
    neighbors: int,
    test_size: float,
    seed: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Dataset",
                "Method",
                "Classifier",
                "Maximum",
                "Mean",
                "Standard deviation",
                "Minimum",
                "Repeats",
                "K",
                "Test size",
                "Seed",
            ]
        )
        writer.writerow(
            [
                dataset,
                method,
                classifier,
                f"{summary['maximum']:.2f}%",
                f"{summary['mean']:.2f}%",
                f"{summary['standard_deviation']:.2f}%",
                f"{summary['minimum']:.2f}%",
                repeats,
                neighbors,
                test_size,
                seed,
            ]
        )
        writer.writerow([])
        writer.writerow(["Run", "Seed", "Accuracy"])
        for index, row in enumerate(rows, start=1):
            writer.writerow(
                [index, int(row["seed"]), f"{float(row['accuracy']) * 100.0:.2f}%"]
            )


def write_table_csv(
    path: Path,
    summaries: list[tuple[str, str, str, dict[str, float]]],
    repeats: int,
    neighbors: int,
    test_size: float,
    seed: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Dataset",
                "Method",
                "Classifier",
                "Maximum",
                "Mean",
                "Standard deviation",
                "Minimum",
                "Repeats",
                "K",
                "Test size",
                "Seed",
            ]
        )
        for dataset, method, classifier, summary in summaries:
            writer.writerow(
                [
                    dataset,
                    method,
                    classifier,
                    f"{summary['maximum']:.2f}%",
                    f"{summary['mean']:.2f}%",
                    f"{summary['standard_deviation']:.2f}%",
                    f"{summary['minimum']:.2f}%",
                    repeats,
                    neighbors,
                    test_size,
                    seed,
                ]
            )


def write_confusion_csv(
    path: Path,
    dataset: str,
    labels: np.ndarray,
    matrices: dict[str, np.ndarray],
    accuracies: dict[str, float],
    seed: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["Dataset", "Method", "True class", "Predicted class", "Count", "Accuracy", "Seed"]
        )
        for method, matrix in matrices.items():
            for true_index, true_label in enumerate(labels):
                for pred_index, pred_label in enumerate(labels):
                    writer.writerow(
                        [
                            dataset,
                            method,
                            str(true_label),
                            str(pred_label),
                            int(matrix[true_index, pred_index]),
                            f"{accuracies[method] * 100.0:.2f}%",
                            seed,
                        ]
                    )


def plot_confusion(
    output_path: Path,
    dataset: str,
    labels: np.ndarray,
    matrices: dict[str, np.ndarray],
    accuracies: dict[str, float],
    seed: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), dpi=220)
    vmax = max(int(matrix.max()) for matrix in matrices.values())
    for ax, method in zip(axes, ("TDPE", "SCR-TDPE")):
        matrix = matrices[method]
        row_totals = matrix.sum(axis=1, keepdims=True)
        percentages = np.divide(
            matrix * 100.0,
            row_totals,
            out=np.zeros_like(matrix, dtype=float),
            where=row_totals != 0,
        )
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, vmax))
        ax.set_xticks(range(labels.size), [str(label) for label in labels], rotation=35, ha="right")
        ax.set_yticks(range(labels.size), [str(label) for label in labels])
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(f"{method} (accuracy={accuracies[method] * 100.0:.2f}%, seed={seed})")
        threshold = max(1, vmax) * 0.52
        for i in range(labels.size):
            for j in range(labels.size):
                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]}\n{percentages[i, j]:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if matrix[i, j] > threshold else "black",
                )
    fig.suptitle(f"{dataset.upper()} TDPE vs SCR-TDPE KNN confusion matrices", fontsize=13)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_classifier_comparison(
    output_path: Path,
    dataset: str,
    summaries: dict[str, dict[str, dict[str, float]]],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), dpi=220, sharey=True)
    x = np.arange(len(CLASSIFIER_NAMES))
    for ax, method in zip(axes, ("TDPE", "SCR-TDPE")):
        means = [summaries[method][name]["mean"] for name in CLASSIFIER_NAMES]
        stds = [summaries[method][name]["standard_deviation"] for name in CLASSIFIER_NAMES]
        bars = ax.bar(x, means, yerr=stds, capsize=3, color="#4e79a7", edgecolor="#1f3a5f")
        ax.set_xticks(x, CLASSIFIER_NAMES)
        ax.set_xlabel("Classifier")
        ax.set_title(method)
        ax.set_ylim(0.0, 100.0)
        ax.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.45)
        ax.tick_params(direction="in", top=True, right=True)
        for bar, mean in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(99.0, mean + 1.2),
                f"{mean:.2f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    axes[0].set_ylabel("Accuracy (%)")
    fig.suptitle(f"{dataset.upper()} classifier comparison (mean ± std, 30 splits)", fontsize=13)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_dataset(
    dataset: str,
    data_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    repeats: int,
    neighbors: int,
    test_size: float,
    seed: int,
    confusion_seed: int,
) -> None:
    loaded: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for method, template in METHOD_FILES.items():
        loaded[method] = load_feature_file(data_dir / template.format(dataset=dataset))
    labels = loaded["TDPE"][2]
    if not np.array_equal(labels, loaded["SCR-TDPE"][2]):
        raise ValueError(f"{dataset}: TDPE and SCR-TDPE labels differ")
    if not np.array_equal(loaded["TDPE"][1], loaded["SCR-TDPE"][1]):
        raise ValueError(f"{dataset}: TDPE and SCR-TDPE labels order differs")

    table_summaries: list[tuple[str, str, str, dict[str, float]]] = []
    matrices: dict[str, np.ndarray] = {}
    confusion_accuracies: dict[str, float] = {}
    multi_summaries: dict[str, dict[str, dict[str, float]]] = {
        "TDPE": {},
        "SCR-TDPE": {},
    }
    for method in ("TDPE", "SCR-TDPE"):
        X, y, _ = loaded[method]
        knn_rows = repeated_classifier_scores(
            X, y, "KNN", repeats, test_size, seed, neighbors
        )
        knn_summary = summarize_rows(knn_rows)
        write_summary_csv(
            results_dir / f"{dataset}_{method.lower().replace('-', '_')}_knn_table.csv",
            dataset,
            method,
            "KNN",
            knn_rows,
            knn_summary,
            repeats,
            neighbors,
            test_size,
            seed,
        )

        confusion_model = make_classifier("KNN", confusion_seed, neighbors)
        matrix, accuracy = confusion_for_split(
            confusion_model, X, y, test_size=test_size, seed=confusion_seed
        )
        matrices[method] = matrix
        confusion_accuracies[method] = accuracy

        for classifier in CLASSIFIER_NAMES:
            rows = repeated_classifier_scores(
                X, y, classifier, repeats, test_size, seed, neighbors
            )
            summary = summarize_rows(rows)
            multi_summaries[method][classifier] = summary
            write_summary_csv(
                results_dir
                / f"{dataset}_{method.lower().replace('-', '_')}_{classifier.lower()}_summary.csv",
                dataset,
                method,
                classifier,
                rows,
                summary,
                repeats,
                neighbors,
                test_size,
                seed,
            )
            table_summaries.append((dataset, method, classifier, summary))

    write_table_csv(
        results_dir / f"{dataset}_scr_tdpe_knn_table.csv",
        [item for item in table_summaries if item[2] == "KNN"],
        repeats,
        neighbors,
        test_size,
        seed,
    )
    write_confusion_csv(
        results_dir / f"{dataset}_scr_tdpe_confusion.csv",
        dataset,
        labels,
        matrices,
        confusion_accuracies,
        confusion_seed,
    )
    plot_confusion(
        figures_dir / f"{dataset}_scr_tdpe_confusion.png",
        dataset,
        labels,
        matrices,
        confusion_accuracies,
        confusion_seed,
    )
    write_table_csv(
        results_dir / f"{dataset}_scr_tdpe_multi_classifier_table.csv",
        table_summaries,
        repeats,
        neighbors,
        test_size,
        seed,
    )
    plot_classifier_comparison(
        figures_dir / f"{dataset}_scr_tdpe_multi_classifier.png",
        dataset,
        multi_summaries,
    )

    print(f"{dataset.upper()} labels: {[str(label) for label in labels]}")
    for method in ("TDPE", "SCR-TDPE"):
        summary = next(item[3] for item in table_summaries if item[1] == method and item[2] == "KNN")
        print(
            f"{dataset} {method}-KNN: "
            f"Maximum={summary['maximum']:.2f}% "
            f"Mean={summary['mean']:.2f}% "
            f"Std={summary['standard_deviation']:.2f}% "
            f"Minimum={summary['minimum']:.2f}%"
        )
    print(f"{dataset} confusion CSV: {results_dir / f'{dataset}_scr_tdpe_confusion.csv'}")
    print(f"{dataset} confusion figure: {figures_dir / f'{dataset}_scr_tdpe_confusion.png'}")
    print(f"{dataset} classifier table: {results_dir / f'{dataset}_scr_tdpe_multi_classifier_table.csv'}")
    print(f"{dataset} classifier figure: {figures_dir / f'{dataset}_scr_tdpe_multi_classifier.png'}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TDPE/SCR-TDPE P1 bearing diagnosis experiments."
    )
    parser.add_argument("--datasets", nargs="+", choices=("hust", "seu"), default=("hust", "seu"))
    parser.add_argument("--data-dir", type=Path, default=Path("processed"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--neighbors", type=int, default=1)
    parser.add_argument("--test-size", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confusion-seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    for dataset in args.datasets:
        run_dataset(
            dataset=dataset,
            data_dir=args.data_dir,
            results_dir=args.results,
            figures_dir=args.figures,
            repeats=args.repeats,
            neighbors=args.neighbors,
            test_size=args.test_size,
            seed=args.seed,
            confusion_seed=args.confusion_seed,
        )


if __name__ == "__main__":
    main()
