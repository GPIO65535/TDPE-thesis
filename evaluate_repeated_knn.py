import argparse
import csv
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


DEFAULT_OUTPUT = Path("results")
DEFAULT_MODEL_OUTPUT = Path("models")


def load_feature_file(path):
    data = np.load(path, allow_pickle=True)
    required = {"X", "y", "labels"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"{path} missing fields: {sorted(missing)}")
    X = np.asarray(data["X"], dtype=float)
    y = np.asarray(data["y"], dtype=int)
    labels = np.asarray(data["labels"])
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if y.ndim != 1:
        raise ValueError(f"y must be 1D, got shape {y.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X rows {X.shape[0]} != y length {y.shape[0]}")
    return X, y, labels


def balance_to_min_class(X, y, seed):
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    min_count = int(counts.min())
    selected = []
    for cls in classes:
        indices = np.flatnonzero(y == cls)
        chosen = rng.choice(indices, size=min_count, replace=False)
        selected.extend(chosen.tolist())
    selected = np.asarray(selected, dtype=int)
    rng.shuffle(selected)
    return X[selected], y[selected]


def summarize_accuracies(accuracies):
    values = np.asarray(accuracies, dtype=float) * 100.0
    return {
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "standard_deviation": float(values.std(ddof=0)),
        "minimum": float(values.min()),
    }


def repeated_knn(X, y, repeats=20, n_neighbors=3, test_size=0.5, seed=42):
    accuracies = []
    runs = []
    for offset in range(repeats):
        current_seed = seed + offset
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=current_seed,
            stratify=y,
        )
        model = KNeighborsClassifier(n_neighbors=n_neighbors)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        accuracy = float(accuracy_score(y_test, pred))
        accuracies.append(accuracy)
        runs.append(
            {
                "seed": current_seed,
                "accuracy": accuracy,
                "model": model,
                "train_size": int(X_train.shape[0]),
                "test_size": int(X_test.shape[0]),
            }
        )
    return accuracies, runs


def dataset_name_from_path(path):
    return Path(path).stem.replace("_tdpe_features", "")


def save_summary(path, dataset_name, method, summary, accuracies, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Dataset", "Method", "Maximum", "Mean", "Standard deviation", "Minimum", "Repeats", "K", "Test size"])
        writer.writerow([
            dataset_name,
            method,
            f"{summary['maximum']:.2f}%",
            f"{summary['mean']:.2f}%",
            f"{summary['standard_deviation']:.2f}%",
            f"{summary['minimum']:.2f}%",
            args.repeats,
            args.neighbors,
            args.test_size,
        ])
        writer.writerow([])
        writer.writerow(["Run", "Accuracy"])
        for index, accuracy in enumerate(accuracies, start=1):
            writer.writerow([index, f"{accuracy * 100.0:.2f}%"])


def save_best_model(path, best_run, labels, dataset_name, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": best_run["model"],
        "labels": np.asarray(labels),
        "dataset": dataset_name,
        "method": "TDPE-KNN",
        "best_seed": best_run["seed"],
        "best_accuracy": best_run["accuracy"],
        "neighbors": args.neighbors,
        "test_size": args.test_size,
        "balance_min": args.balance_min,
        "train_size": best_run["train_size"],
        "test_count": best_run["test_size"],
    }
    joblib.dump(payload, path)


def evaluate_file(path, args):
    X, y, labels = load_feature_file(path)
    if args.balance_min:
        X, y = balance_to_min_class(X, y, args.seed)

    accuracies, runs = repeated_knn(
        X,
        y,
        repeats=args.repeats,
        n_neighbors=args.neighbors,
        test_size=args.test_size,
        seed=args.seed,
    )
    summary = summarize_accuracies(accuracies)
    dataset_name = dataset_name_from_path(path)
    output_path = Path(args.output) / f"{dataset_name}_tdpe_knn_summary.csv"
    save_summary(output_path, dataset_name, "TDPE-KNN", summary, accuracies, args)

    best_run = max(runs, key=lambda run: run["accuracy"])
    model_path = Path(args.model_output) / f"{dataset_name}_tdpe_knn_best.joblib"
    save_best_model(model_path, best_run, labels, dataset_name, args)

    print("=" * 72)
    print(f"数据集文件: {path}")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(f"labels: {[str(label) for label in labels]}")
    print(f"重复次数: {args.repeats}, K: {args.neighbors}, test_size: {args.test_size}")
    if args.balance_min:
        print("类别均衡: 已启用 --balance-min")
    print("TDPE-KNN recognition rate:")
    print(f"  Maximum: {summary['maximum']:.2f}%")
    print(f"  Mean: {summary['mean']:.2f}%")
    print(f"  Standard deviation: {summary['standard_deviation']:.2f}%")
    print(f"  Minimum: {summary['minimum']:.2f}%")
    print(f"最佳模型准确率: {best_run['accuracy'] * 100.0:.2f}% (seed={best_run['seed']})")
    print(f"结果表已保存: {output_path}")
    print(f"最佳模型已保存: {model_path}")
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Repeat TDPE-KNN classification and summarize recognition rates.")
    parser.add_argument("files", nargs="*", type=Path, help="TDPE feature npz files")
    parser.add_argument("--repeats", type=int, default=20, help="number of random train/test splits")
    parser.add_argument("--neighbors", "-k", type=int, default=3, help="K value for KNN")
    parser.add_argument("--test-size", type=float, default=0.5, help="test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="first random seed")
    parser.add_argument("--balance-min", action="store_true", help="downsample each class to the smallest class count")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="output folder")
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL_OUTPUT, help="folder to save the best KNN model")
    return parser.parse_args()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    files = args.files or [Path("processed/hust_tdpe_features.npz")]
    for path in files:
        evaluate_file(path, args)


if __name__ == "__main__":
    main()
