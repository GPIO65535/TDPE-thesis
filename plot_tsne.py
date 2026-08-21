import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


DEFAULT_OUTPUT = Path("figures")


def load_features(path):
    data = np.load(path, allow_pickle=True)
    required = {"X", "y", "labels"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"{path} missing fields: {sorted(missing)}")
    return np.asarray(data["X"], dtype=float), np.asarray(data["y"], dtype=int), np.asarray(data["labels"])


def compute_tsne_coordinates(X, seed=42, perplexity=30.0):
    X = np.asarray(X, dtype=float)
    if X.shape[0] <= perplexity:
        perplexity = max(2.0, (X.shape[0] - 1) / 3.0)
    X_scaled = StandardScaler().fit_transform(X)
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    )
    return tsne.fit_transform(X_scaled)


def dataset_name_from_path(path):
    return Path(path).stem.replace("_tdpe_features", "")


def save_coordinates(path, coords, y, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x", "y", "label_id", "label"])
        for point, label_id in zip(coords, y):
            writer.writerow([float(point[0]), float(point[1]), int(label_id), str(labels[int(label_id)])])


def plot_tsne(coords, y, labels, output_path, title="TDPE"):
    markers = ["*", "^", "o", "D", "s", "P", "X", "v"]
    colors = ["#e15759", "#59a14f", "#4e79a7", "#4ec7d9", "#c49a42", "#af7aa1", "#f28e2b", "#76b7b2"]

    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=220)
    for index, label in enumerate(labels):
        mask = y == index
        marker = markers[index % len(markers)]
        color = colors[index % len(colors)]
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=13,
            marker=marker,
            linewidths=0.55,
            edgecolors=color,
            facecolors="none" if marker in ["o", "s", "D"] else color,
            label=str(label),
            alpha=0.9,
        )

    ax.set_title(title, fontsize=13)
    ax.grid(True, linestyle="--", linewidth=0.55, alpha=0.45)
    ax.tick_params(direction="in", top=True, right=True, labelsize=8)
    ax.legend(loc="best", fontsize=8, frameon=True)
    ax.set_xlabel("t-SNE 1", fontsize=10)
    ax.set_ylabel("t-SNE 2", fontsize=10)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_file(path, args):
    X, y, labels = load_features(path)
    coords = compute_tsne_coordinates(X, seed=args.seed, perplexity=args.perplexity)
    dataset_name = dataset_name_from_path(path)
    figure_path = Path(args.output) / f"{dataset_name}_tdpe_tsne.png"
    coord_path = Path(args.output) / f"{dataset_name}_tdpe_tsne_coordinates.csv"
    plot_tsne(coords, y, labels, figure_path, title=args.title or f"{dataset_name.upper()} TDPE")
    save_coordinates(coord_path, coords, y, labels)

    print("=" * 72)
    print(f"数据集文件: {path}")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(f"t-SNE perplexity: {args.perplexity}, seed: {args.seed}")
    print(f"图片已保存: {figure_path}")
    print(f"二维坐标已保存: {coord_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Plot t-SNE visualization for TDPE feature npz files.")
    parser.add_argument("files", nargs="*", type=Path, help="TDPE feature npz files")
    parser.add_argument("--perplexity", type=float, default=30.0, help="t-SNE perplexity")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="output folder")
    parser.add_argument("--title", default=None, help="figure title; default uses dataset name")
    return parser.parse_args()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    files = args.files or [Path("processed/hust_tdpe_features.npz")]
    for path in files:
        plot_file(path, args)


if __name__ == "__main__":
    main()

