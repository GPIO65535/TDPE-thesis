"""TDPE / SCR-TDPE 一体化脚本。

本文件把原来的四类 Python 功能合并到一个入口：

1. ``prepare``：读取 CWRU、HUST、SEU 原始数据，分段并计算原始 TDPE；
2. ``scr``：从已有 ``*_segments.npz`` 计算 SCR-TDPE；
3. ``evaluate``：用重复随机划分的 KNN 评估特征；
4. ``tsne``：对特征执行标准化 t-SNE 并保存图片和坐标；
5. ``self-test``：检查核心公式、特征尺寸和有限值。

核心处理链保持原代码不变：

    原始信号 -> 粗粒化 -> NCDF -> DFT 幅值谱 -> 相邻差分点
    -> 时频二维点合并 -> n*n 概率矩阵 P

原始 TDPE 在 P 上直接计算 Shannon 熵；SCR-TDPE 在同一个 P 上把 n*n 个
网格概率降序排序成一维序列，再执行 CSDEn 式流程：累积分布 F、累积残差
``R = 1 - F``、归一化 Q 和 Shannon 熵（``2*ln(n)`` 归一化）。也就是说，
SCR-TDPE 只改变 P 之后的熵计算分支，不改变 TDPE 的二维模式生成过程。

依赖：numpy、scipy、scikit-learn、joblib、matplotlib。
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Callable
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.special import ndtr
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# 1. 全局默认参数
# ---------------------------------------------------------------------------

# 默认数据集根目录就是本脚本所在的论文目录，避免依赖当前 PowerShell 路径。
DEFAULT_ROOT = Path(__file__).resolve().parent
# 输出目录仍使用相对路径，便于用户通过 --output 自定义结果位置。
DEFAULT_OUTPUT = Path("processed")
DEFAULT_RESULT_OUTPUT = Path("results")
DEFAULT_MODEL_OUTPUT = Path("models")
DEFAULT_FIGURE_OUTPUT = Path("figures")

SEGMENT_LENGTH = 2048
MAX_SEGMENTS_PER_CLASS = 200
TDPE_MAX_SCALE = 10
TDPE_GRID_DENSITY = 15


# ---------------------------------------------------------------------------
# 2. TDPE / SCR-TDPE 核心计算
# ---------------------------------------------------------------------------

def to_signal_array(values: np.ndarray | list[float]) -> np.ndarray:
    """把读取到的数据转换为浮点数组，并拒绝空信号。

    参数
    ----
    values : array-like
        MAT、XLS 或 CSV 中读取的原始数值。

    返回
    ----
    ndarray
        浮点信号数组。二维数组在后续分段时会展平成一维。
    """
    signal = np.asarray(values, dtype=float)
    if signal.size == 0:
        raise ValueError("signal has no numeric values")
    return signal


def make_segments(
    signal: np.ndarray,
    length: int = SEGMENT_LENGTH,
    step: int | None = None,
    max_segments: int | None = MAX_SEGMENTS_PER_CLASS,
) -> np.ndarray:
    """按固定长度和步长切片信号。

    参数
    ----
    signal : array-like
        一维原始振动信号。
    length : int
        每个样本的点数，默认 2048。
    step : int or None
        相邻切片起点间隔。``length//2`` 表示 50%% 重叠；``length`` 表示
        非重叠。为 None 时使用 ``length``。
    max_segments : int or None
        每类最多保留的切片数；None 表示保留全部切片。
    """
    if length <= 0:
        raise ValueError("length must be positive")
    if step is None:
        step = length
    if step <= 0:
        raise ValueError("step must be positive")

    signal = np.asarray(signal, dtype=float).reshape(-1)
    segments = []
    for start in range(0, signal.size - length + 1, step):
        segments.append(signal[start : start + length])
        if max_segments is not None and len(segments) >= max_segments:
            break
    if not segments:
        raise ValueError(f"not enough data to make one segment of length {length}")
    return np.asarray(segments, dtype=float)


def coarse_grain(signal: np.ndarray, scale: int) -> np.ndarray:
    """执行多尺度粗粒化：每 ``scale`` 个点求一个均值。"""
    if scale < 1:
        raise ValueError("scale must be >= 1")
    signal = np.asarray(signal, dtype=float).reshape(-1)
    usable = signal.size // scale * scale
    if usable < scale:
        raise ValueError(f"signal length {signal.size} is too short for scale {scale}")
    return signal[:usable].reshape(-1, scale).mean(axis=1)


def standard_normal_map(values: np.ndarray) -> np.ndarray:
    """对数据做标准化后映射到标准正态累积分布 NCDF。"""
    values = np.asarray(values, dtype=float).reshape(-1)
    std = values.std()
    if std > 0:
        values = (values - values.mean()) / std
    else:
        # 常值信号的标准差为 0，此时将其中心化后映射到 0.5。
        values = values - values.mean()
    return ndtr(values)


def two_dimensional_difference_points(values: np.ndarray) -> np.ndarray:
    """由 NCDF 序列生成二维相邻差分点 ``(x_i, y_i)``。"""
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size < 3:
        return np.empty((0, 2), dtype=float)
    x_axis = values[1:-1] - values[:-2]
    y_axis = values[2:] - values[1:-1]
    return np.column_stack((x_axis, y_axis))


def time_frequency_difference_points(signal: np.ndarray) -> np.ndarray:
    """生成时域和频域二维差分点并合并。

    频域保持原实现，使用完整 FFT 的幅值谱 ``abs(fft(signal))``，不改为
    ``rfft``，这样与已有 TDPE 特征保持一致。
    """
    signal = np.asarray(signal, dtype=float).reshape(-1)
    if signal.size < 3:
        return np.empty((0, 2), dtype=float)

    magnitude_spectrum = np.abs(np.fft.fft(signal))
    mapped_time = standard_normal_map(signal)
    mapped_frequency = standard_normal_map(magnitude_spectrum)

    time_points = two_dimensional_difference_points(mapped_time)
    frequency_points = two_dimensional_difference_points(mapped_frequency)
    return np.vstack((time_points, frequency_points))


def probability_matrix(
    signal: np.ndarray,
    grid_density: int = TDPE_GRID_DENSITY,
) -> np.ndarray | None:
    """按原论文 TDPE 前处理生成 ``grid_density * grid_density`` 概率矩阵 P。

    ``P[i,j]`` 是落入二维网格的时频差分点数量除以全部二维点数。
    这里保留完整矩阵，包括概率为 0 的网格，因为 SCR-TDPE 需要利用
    网格的空间位置和累积结构。
    """
    if grid_density < 2:
        raise ValueError("grid_density must be >= 2")
    signal = np.asarray(signal, dtype=float).reshape(-1)
    if signal.size < 3:
        return None

    points = time_frequency_difference_points(signal)
    if points.size == 0:
        return None

    hist, _, _ = np.histogram2d(
        points[:, 0],
        points[:, 1],
        bins=grid_density,
        range=[[-1.0, 1.0], [-1.0, 1.0]],
    )
    return hist / points.shape[0]


def tdpe(signal: np.ndarray, grid_density: int = TDPE_GRID_DENSITY) -> float:
    """计算原始二维模式熵 TDPE。

    参数
    ----
    signal : array-like
        当前尺度下的一维信号。
    grid_density : int
        二维网格边长 n，默认 n=15。
    """
    probabilities_matrix = probability_matrix(signal, grid_density)
    if probabilities_matrix is None:
        return 0.0

    positive = probabilities_matrix[probabilities_matrix > 0]
    entropy = -np.sum(positive * np.log(positive))
    return float(entropy / (2.0 * np.log(grid_density)))


def scr_tdpe_from_probability(probabilities: np.ndarray) -> float:
    """从二维概率矩阵 P 计算 SCR-TDPE（V1：排序一维累积残差熵）。

    参数
    ----
    probabilities : ndarray, shape (n, n)
        TDPE 二维网格概率矩阵，也允许传入非归一化计数矩阵；函数内部
        会重新归一化。

    计算过程
    --------
    1. 把 P 的 ``n*n`` 个网格概率（仅取正值）降序排序，得到一维概率
       序列，每个网格对应 CSDEn 的一个 bin；
    2. 累积分布 ``F = cumsum(p)``，累积残差 ``R = 1 - F``；
    3. 归一化 ``Q = R / sum(R)``；
    4. Shannon 熵 ``H = -sum(Q ln Q)``，用 ``2*ln(n)`` 归一化。

    该流程是把 CSDEn（累积谱分布熵）的 bin-CDF-NCRF-Shannon 结构原样
    移植到 TDPE 的二维模式分布上，避免了二维前缀和残差导致的熵饱和。
    """
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[0] != probabilities.shape[1]:
        raise ValueError("probabilities must be a square 2D array")

    grid_density = probabilities.shape[0]
    if grid_density < 2:
        return 0.0
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("probabilities must be finite and non-negative")

    total = probabilities.sum()
    if total <= 0:
        return 0.0
    probabilities = probabilities / total

    positive = probabilities[probabilities > 0]
    sorted_probabilities = np.sort(positive)[::-1]
    cumulative = np.cumsum(sorted_probabilities)
    residual = 1.0 - cumulative
    normalizer = residual.sum()
    if normalizer <= 0:
        return 0.0

    normalized_residual = residual / normalizer
    positive_mask = normalized_residual > 0
    entropy = -np.sum(
        normalized_residual[positive_mask] * np.log(normalized_residual[positive_mask])
    )
    return float(entropy / (2.0 * np.log(grid_density)))


def scr_tdpe(
    signal: np.ndarray,
    grid_density: int = TDPE_GRID_DENSITY,
) -> float:
    """在与 TDPE 完全相同的二维模式上计算 SCR-TDPE。"""
    probabilities = probability_matrix(signal, grid_density)
    if probabilities is None:
        return 0.0
    return scr_tdpe_from_probability(probabilities)


def extract_tdpe_features(
    segments: np.ndarray,
    max_scale: int = TDPE_MAX_SCALE,
    grid_density: int = TDPE_GRID_DENSITY,
) -> np.ndarray:
    """提取原始 TDPE 多尺度特征，输出形状为 ``(样本数, max_scale)``。"""
    segments = np.asarray(segments, dtype=float)
    if segments.ndim != 2:
        raise ValueError("segments must be a 2D array")
    if max_scale < 1:
        raise ValueError("max_scale must be >= 1")

    features = np.zeros((segments.shape[0], max_scale), dtype=float)
    for row, segment in enumerate(segments):
        for scale in range(1, max_scale + 1):
            features[row, scale - 1] = tdpe(
                coarse_grain(segment, scale), grid_density
            )
    return features


def extract_scr_tdpe_features(
    segments: np.ndarray,
    max_scale: int = TDPE_MAX_SCALE,
    grid_density: int = TDPE_GRID_DENSITY,
) -> np.ndarray:
    """提取多尺度 SCR-TDPE 特征，输出 ``(样本数, max_scale)``。

    每个尺度一个 SCR-TDPE 值，与 TDPE 特征保持相同维度规则。
    """
    segments = np.asarray(segments, dtype=float)
    if segments.ndim != 2:
        raise ValueError("segments must be a 2D array")
    if max_scale < 1:
        raise ValueError("max_scale must be >= 1")

    features = np.zeros((segments.shape[0], max_scale), dtype=float)
    for row, segment in enumerate(segments):
        for scale in range(1, max_scale + 1):
            features[row, scale - 1] = scr_tdpe(
                coarse_grain(segment, scale), grid_density
            )
    return features


# ---------------------------------------------------------------------------
# 3. 数据集读取、切片和 NPZ 保存
# ---------------------------------------------------------------------------

def read_cwru_mat_signal(path: Path, channel: str = "DE_time") -> np.ndarray:
    """读取 CWRU MAT 文件中变量名以 ``channel`` 结尾的信号。"""
    mat = loadmat(str(path))
    candidates = [
        key
        for key in mat
        if not key.startswith("__")
        and key.endswith(channel)
        and np.asarray(mat[key]).size > 0
    ]
    if not candidates:
        raise ValueError(f"no variable ending with {channel!r} in {path}")
    return to_signal_array(mat[candidates[0]])


def _split_numeric_row(line: str) -> list[float]:
    """解析逗号或空格分隔的一行数值；表头行返回空列表。"""
    parts = (
        [part for part in line.strip().split(",") if part.strip()]
        if "," in line
        else line.strip().split()
    )
    values = []
    for part in parts:
        try:
            values.append(float(part))
        except ValueError:
            return []
    return values


def read_data_block_signal(path: Path, channel_index: int) -> np.ndarray:
    """读取 HUST XLS 或 SEU CSV 中 ``Data`` 标记后的指定列。"""
    if channel_index < 0:
        raise ValueError("channel_index must be >= 0")
    values = []
    in_data = False
    with Path(path).open("r", encoding="utf-8-sig", errors="ignore") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            first_token = stripped.split()[0].strip(",").lower()
            if not in_data:
                if first_token == "data":
                    in_data = True
                continue
            row = _split_numeric_row(stripped)
            if len(row) > channel_index:
                values.append(row[channel_index])
    return to_signal_array(values)


def read_hust_xls_signal(path: Path, channel_index: int = 2) -> np.ndarray:
    """读取 HUST 数据的第 3 列（零基索引 2）。"""
    return read_data_block_signal(path, channel_index=channel_index)


def read_seu_csv_signal(path: Path, channel_index: int = 1) -> np.ndarray:
    """读取 SEU 数据的第 2 列（零基索引 1）。"""
    return read_data_block_signal(path, channel_index=channel_index)


def _merge_class_segments(
    class_specs: list[tuple[str, Callable[[], np.ndarray]]],
    segment_length: int,
    step: int,
    max_segments: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """读取多个类别并合并为 X、y、labels、counts。"""
    all_segments = []
    labels = []
    label_names = []
    counts: dict[str, int] = {}

    for label_id, (label_name, reader) in enumerate(class_specs):
        signal = reader()
        segments = make_segments(
            signal,
            length=segment_length,
            step=step,
            max_segments=max_segments,
        )
        all_segments.append(segments)
        labels.extend([label_id] * len(segments))
        label_names.append(label_name)
        counts[label_name] = len(segments)

    return (
        np.vstack(all_segments),
        np.asarray(labels, dtype=int),
        np.asarray(label_names),
        counts,
    )


def get_cwru_specs(base: Path) -> list[tuple[str, Path]]:
    """返回固定的 CWRU 10 类文件清单。"""
    return [
        ("normal", base / "Normal" / "97_Normal_0.mat"),
        ("inner_007", base / "12k_Drive_End_Bearing_Fault_Data" / "IR" / "007" / "105_0.mat"),
        ("inner_014", base / "12k_Drive_End_Bearing_Fault_Data" / "IR" / "014" / "169_0.mat"),
        ("inner_021", base / "12k_Drive_End_Bearing_Fault_Data" / "IR" / "021" / "209_0.mat"),
        ("ball_007", base / "12k_Drive_End_Bearing_Fault_Data" / "B" / "007" / "118_0.mat"),
        ("ball_014", base / "12k_Drive_End_Bearing_Fault_Data" / "B" / "014" / "185_0.mat"),
        ("ball_021", base / "12k_Drive_End_Bearing_Fault_Data" / "B" / "021" / "222_0.mat"),
        ("outer_007_at6", base / "12k_Drive_End_Bearing_Fault_Data" / "OR" / "007" / "@6" / "130@6_0.mat"),
        ("outer_014_at6", base / "12k_Drive_End_Bearing_Fault_Data" / "OR" / "014" / "197@6_0.mat"),
        ("outer_021_at6", base / "12k_Drive_End_Bearing_Fault_Data" / "OR" / "021" / "@6" / "234_0.mat"),
    ]


def prepare_cwru(
    root: Path,
    segment_length: int,
    max_segments: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """CWRU：DE_time、2048 点、50%% 重叠、10 类、每类最多 200 段。"""
    base = Path(root) / "CWRU-dataset-main"
    specs = get_cwru_specs(base)
    class_specs = [
        (name, lambda path=path: read_cwru_mat_signal(path, channel="DE_time"))
        for name, path in specs
    ]
    return _merge_class_segments(
        class_specs, segment_length, segment_length // 2, max_segments
    )


def prepare_hust(
    root: Path,
    segment_length: int,
    max_segments: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """HUST：30 Hz、第 3 列、2048 点、50%% 重叠、5 类。"""
    base = Path(root) / "HUST-dataset"
    specs = [
        ("health", base / "H_30Hz.xls"),
        ("inner", base / "I_30Hz.xls"),
        ("outer", base / "O_30Hz.xls"),
        ("ball", base / "B_30Hz.xls"),
        ("combination", base / "C_30Hz.xls"),
    ]
    class_specs = [
        (name, lambda path=path: read_hust_xls_signal(path, channel_index=2))
        for name, path in specs
    ]
    return _merge_class_segments(
        class_specs, segment_length, segment_length // 2, max_segments
    )


def prepare_seu(
    root: Path,
    segment_length: int,
    max_segments: int,
    seu_channel: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """SEU：bearingset、20 Hz、0 负载、第 2 列、2048 点、非重叠、5 类。"""
    base = Path(root) / "SEU-datasets-master" / "gearbox" / "bearingset"
    specs = [
        ("health", base / "health_20_0.csv"),
        ("inner", base / "inner_20_0.csv"),
        ("outer", base / "outer_20_0.csv"),
        ("ball", base / "ball_20_0.csv"),
        ("combination", base / "comb_20_0.csv"),
    ]
    class_specs = [
        (name, lambda path=path: read_seu_csv_signal(path, channel_index=seu_channel))
        for name, path in specs
    ]
    return _merge_class_segments(
        class_specs, segment_length, segment_length, max_segments
    )


def save_dataset(
    name: str,
    output_dir: Path,
    segments: np.ndarray,
    labels: np.ndarray,
    label_names: np.ndarray,
    counts: dict[str, int],
    segment_length: int,
    max_scale: int,
    grid_density: int,
) -> tuple[Path, Path, np.ndarray]:
    """保存原始切片和原始 TDPE 特征，不覆盖已有 SCR 文件。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    segment_path = output_dir / f"{name}_segments.npz"
    feature_path = output_dir / f"{name}_tdpe_features.npz"

    np.savez_compressed(
        segment_path,
        X=segments,
        y=labels,
        labels=label_names,
        counts=np.asarray([counts[label] for label in label_names]),
        segment_length=segment_length,
    )

    features = extract_tdpe_features(segments, max_scale, grid_density)
    np.savez_compressed(
        feature_path,
        X=features,
        y=labels,
        labels=label_names,
        counts=np.asarray([counts[label] for label in label_names]),
        scales=np.arange(1, max_scale + 1),
        grid_density=grid_density,
        feature_method="TDPE",
    )
    return segment_path, feature_path, features


def save_scr_tdpe_features_from_segments(
    segment_path: Path,
    output_path: Path,
    max_scale: int = TDPE_MAX_SCALE,
    grid_density: int = TDPE_GRID_DENSITY,
) -> tuple[Path, np.ndarray]:
    """从已有切片 NPZ 生成 SCR-TDPE 特征 NPZ。

    该函数不会重新读取原始数据，也不会覆盖 ``*_tdpe_features.npz``。
    """
    segment_path = Path(segment_path)
    output_path = Path(output_path)
    with np.load(segment_path, allow_pickle=True) as data:
        required = {"X", "y", "labels"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"{segment_path} missing fields: {sorted(missing)}")
        segments = np.asarray(data["X"], dtype=float)
        labels = np.asarray(data["y"], dtype=int)
        label_names = np.asarray(data["labels"])
        counts = np.asarray(data["counts"]) if "counts" in data.files else None

    features = extract_scr_tdpe_features(
        segments,
        max_scale=max_scale,
        grid_density=grid_density,
    )
    payload = {
        "X": features,
        "y": labels,
        "labels": label_names,
        "scales": np.arange(1, max_scale + 1),
        "grid_density": grid_density,
        "feature_method": "SCR-TDPE",
    }
    if counts is not None:
        payload["counts"] = counts
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)
    return output_path, features


def _preparer(name: str, args: argparse.Namespace):
    """根据数据集名返回对应的读取函数结果。"""
    if name == "cwru":
        return prepare_cwru(args.root, args.segment_length, args.max_segments)
    if name == "hust":
        return prepare_hust(args.root, args.segment_length, args.max_segments)
    if name == "seu":
        return prepare_seu(
            args.root, args.segment_length, args.max_segments, args.seu_channel
        )
    raise ValueError(f"unknown dataset: {name}")


def run_prepare_dataset(name: str, args: argparse.Namespace) -> None:
    """执行一个数据集的分段、TDPE 计算和保存。"""
    segments, labels, label_names, counts = _preparer(name, args)
    segment_path, feature_path, features = save_dataset(
        name,
        args.output,
        segments,
        labels,
        label_names,
        counts,
        args.segment_length,
        args.max_scale,
        args.grid_density,
    )
    print(f"[{name}] segments: {segments.shape}, saved to {segment_path}")
    print(f"[{name}] tdpe features: {features.shape}, saved to {feature_path}")
    print(f"[{name}] class counts: {counts}")


def run_scr_dataset(name: str, args: argparse.Namespace) -> None:
    """从一个数据集的切片 NPZ 生成 SCR-TDPE 特征。"""
    segment_path = args.segments_file or (
        Path(args.output) / f"{name}_segments.npz"
    )
    output_path = args.scr_output or (
        Path(args.output) / f"{name}_scr_tdpe_features.npz"
    )
    saved_path, features = save_scr_tdpe_features_from_segments(
        segment_path,
        output_path,
        max_scale=args.max_scale,
        grid_density=args.grid_density,
    )
    print(f"[{name}] SCR-TDPE features: {features.shape}, saved to {saved_path}")


# ---------------------------------------------------------------------------
# 4. KNN 重复评估
# ---------------------------------------------------------------------------

def load_feature_file(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """读取特征 NPZ，并检查 X、y、labels 的尺寸一致性。"""
    path = Path(path)
    with np.load(path, allow_pickle=True) as data:
        required = {"X", "y", "labels"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"{path} missing fields: {sorted(missing)}")
        X = np.asarray(data["X"], dtype=float)
        y = np.asarray(data["y"], dtype=int)
        labels = np.asarray(data["labels"])
        metadata = {
            key: data[key].item() if np.asarray(data[key]).ndim == 0 else np.asarray(data[key])
            for key in data.files
            if key not in {"X", "y", "labels"}
        }
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if y.ndim != 1:
        raise ValueError(f"y must be 1D, got shape {y.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X rows {X.shape[0]} != y length {y.shape[0]}")
    return X, y, labels, metadata


def balance_to_min_class(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """随机下采样，使所有类别样本数等于最小类别数。"""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    min_count = int(counts.min())
    selected = []
    for cls in classes:
        indices = np.flatnonzero(y == cls)
        selected.extend(rng.choice(indices, size=min_count, replace=False).tolist())
    selected = np.asarray(selected, dtype=int)
    rng.shuffle(selected)
    return X[selected], y[selected]


def summarize_accuracies(accuracies: list[float]) -> dict[str, float]:
    """把准确率小数转换为百分比并计算最大、均值、标准差、最小值。"""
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
    repeats: int = 20,
    n_neighbors: int = 3,
    test_size: float = 0.5,
    seed: int = 42,
) -> tuple[list[float], list[dict[str, object]]]:
    """重复分层随机划分并用 KNN 计算准确率。"""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if n_neighbors < 1:
        raise ValueError("neighbors must be >= 1")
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


def dataset_name_from_path(path: Path) -> str:
    """从特征文件名提取数据集名。"""
    stem = Path(path).stem
    for suffix in ("_scr_tdpe_features", "_tdpe_features", "_segments"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def feature_method_from_metadata(path: Path, metadata: dict[str, object]) -> str:
    """优先读取 NPZ 中的方法名，否则根据文件名推断。"""
    method = metadata.get("feature_method")
    if method is not None:
        return str(method)
    return "SCR-TDPE" if "scr_tdpe" in Path(path).stem else "TDPE"


def save_summary(
    path: Path,
    dataset_name: str,
    method: str,
    summary: dict[str, float],
    accuracies: list[float],
    repeats: int,
    neighbors: int,
    test_size: float,
) -> None:
    """保存重复 KNN 的汇总 CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Dataset",
                "Method",
                "Maximum",
                "Mean",
                "Standard deviation",
                "Minimum",
                "Repeats",
                "K",
                "Test size",
            ]
        )
        writer.writerow(
            [
                dataset_name,
                method,
                f"{summary['maximum']:.2f}%",
                f"{summary['mean']:.2f}%",
                f"{summary['standard_deviation']:.2f}%",
                f"{summary['minimum']:.2f}%",
                repeats,
                neighbors,
                test_size,
            ]
        )
        writer.writerow([])
        writer.writerow(["Run", "Accuracy"])
        for index, accuracy in enumerate(accuracies, start=1):
            writer.writerow([index, f"{accuracy * 100.0:.2f}%"])


def save_best_model(
    path: Path,
    best_run: dict[str, object],
    labels: np.ndarray,
    dataset_name: str,
    method: str,
    neighbors: int,
    test_size: float,
    balance_min: bool,
) -> None:
    """保存重复实验中准确率最高的 KNN 模型和元数据。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": best_run["model"],
        "labels": np.asarray(labels),
        "dataset": dataset_name,
        "method": method,
        "best_seed": best_run["seed"],
        "best_accuracy": best_run["accuracy"],
        "neighbors": neighbors,
        "test_size": test_size,
        "balance_min": balance_min,
        "train_size": best_run["train_size"],
        "test_count": best_run["test_size"],
    }
    joblib.dump(payload, path)


def evaluate_file(path: Path, args: argparse.Namespace) -> dict[str, float]:
    """评估一个特征文件并保存 CSV 和最佳模型。"""
    X, y, labels, metadata = load_feature_file(path)
    method = feature_method_from_metadata(path, metadata)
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
    method_slug = method.lower().replace("-", "_")
    output_path = Path(args.output) / f"{dataset_name}_{method_slug}_knn_summary.csv"
    save_summary(
        output_path,
        dataset_name,
        method,
        summary,
        accuracies,
        args.repeats,
        args.neighbors,
        args.test_size,
    )

    best_run = max(runs, key=lambda run: run["accuracy"])
    model_path = Path(args.model_output) / f"{dataset_name}_{method_slug}_knn_best.joblib"
    save_best_model(
        model_path,
        best_run,
        labels,
        dataset_name,
        method,
        args.neighbors,
        args.test_size,
        args.balance_min,
    )

    print("=" * 72)
    print(f"数据集文件: {path}")
    print(f"方法: {method}")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(f"labels: {[str(label) for label in labels]}")
    print(
        f"重复次数: {args.repeats}, K: {args.neighbors}, "
        f"test_size: {args.test_size}"
    )
    if args.balance_min:
        print("类别均衡: 已启用 --balance-min")
    print(f"{method}-KNN recognition rate:")
    print(f"  Maximum: {summary['maximum']:.2f}%")
    print(f"  Mean: {summary['mean']:.2f}%")
    print(f"  Standard deviation: {summary['standard_deviation']:.2f}%")
    print(f"  Minimum: {summary['minimum']:.2f}%")
    print(
        f"最佳模型准确率: {best_run['accuracy'] * 100.0:.2f}% "
        f"(seed={best_run['seed']})"
    )
    print(f"结果表已保存: {output_path}")
    print(f"最佳模型已保存: {model_path}")
    return summary


# ---------------------------------------------------------------------------
# 5. t-SNE 可视化
# ---------------------------------------------------------------------------

def compute_tsne_coordinates(
    X: np.ndarray,
    seed: int = 42,
    perplexity: float = 30.0,
) -> np.ndarray:
    """标准化特征并计算二维 t-SNE 坐标。"""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 3:
        raise ValueError("X must be a 2D array with at least 3 samples")
    if perplexity <= 0:
        raise ValueError("perplexity must be positive")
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


def save_coordinates(
    path: Path,
    coords: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
) -> None:
    """保存 t-SNE 坐标 CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x", "y", "label_id", "label"])
        for point, label_id in zip(coords, y):
            writer.writerow(
                [float(point[0]), float(point[1]), int(label_id), str(labels[int(label_id)])]
            )


def plot_tsne(
    coords: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    """绘制并保存 t-SNE 散点图。"""
    markers = ["*", "^", "o", "D", "s", "P", "X", "v", "+", "<"]
    colors = [
        "#e15759", "#59a14f", "#4e79a7", "#4ec7d9", "#c49a42",
        "#af7aa1", "#f28e2b", "#76b7b2", "#9c755f", "#edc949",
    ]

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


def plot_file(path: Path, args: argparse.Namespace) -> None:
    """生成一个特征文件的 t-SNE 图片和坐标。"""
    X, y, labels, metadata = load_feature_file(path)
    coords = compute_tsne_coordinates(
        X, seed=args.seed, perplexity=args.perplexity
    )
    dataset_name = dataset_name_from_path(path)
    method = feature_method_from_metadata(path, metadata)
    method_slug = method.lower().replace("-", "_")
    figure_path = Path(args.output) / f"{dataset_name}_{method_slug}_tsne.png"
    coord_path = Path(args.output) / f"{dataset_name}_{method_slug}_tsne_coordinates.csv"
    title = args.title or f"{dataset_name.upper()} {method}"
    plot_tsne(coords, y, labels, figure_path, title=title)
    save_coordinates(coord_path, coords, y, labels)

    print("=" * 72)
    print(f"数据集文件: {path}")
    print(f"方法: {method}")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(f"t-SNE perplexity: {args.perplexity}, seed: {args.seed}")
    print(f"图片已保存: {figure_path}")
    print(f"二维坐标已保存: {coord_path}")


# ---------------------------------------------------------------------------
# 6. 命令行参数和命令入口
# ---------------------------------------------------------------------------

def add_prepare_arguments(parser: argparse.ArgumentParser) -> None:
    """为 prepare 子命令添加数据准备参数。"""
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="数据集根目录")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="NPZ 输出目录")
    parser.add_argument(
        "--dataset", choices=["all", "cwru", "hust", "seu"], default="all",
        help="要处理的数据集；all 表示 CWRU、HUST、SEU 全部处理",
    )
    parser.add_argument("--segment-length", type=int, default=SEGMENT_LENGTH, help="切片长度")
    parser.add_argument("--max-segments", type=int, default=MAX_SEGMENTS_PER_CLASS, help="每类最多切片数")
    parser.add_argument("--max-scale", type=int, default=TDPE_MAX_SCALE, help="最大尺度，默认 1~10")
    parser.add_argument("--grid-density", type=int, default=TDPE_GRID_DENSITY, help="二维网格边长 n")
    parser.add_argument("--seu-channel", type=int, default=1, help="SEU 数值列零基索引，默认第 2 列")


def add_scr_arguments(parser: argparse.ArgumentParser) -> None:
    """为 scr 子命令添加 SCR-TDPE 参数。"""
    parser.add_argument("--dataset", choices=["all", "cwru", "hust", "seu"], default="all", help="要处理的数据集")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="切片输入和默认特征输出目录")
    parser.add_argument("--segments-file", type=Path, default=None, help="指定一个 *_segments.npz；指定后忽略 --dataset")
    parser.add_argument("--scr-output", type=Path, default=None, help="SCR 特征输出路径")
    parser.add_argument("--max-scale", type=int, default=TDPE_MAX_SCALE, help="最大尺度")
    parser.add_argument("--grid-density", type=int, default=TDPE_GRID_DENSITY, help="二维网格边长 n")


def add_evaluate_arguments(parser: argparse.ArgumentParser) -> None:
    """为 evaluate 子命令添加 KNN 参数。"""
    parser.add_argument("files", nargs="*", type=Path, help="TDPE 或 SCR-TDPE 特征 NPZ 文件")
    parser.add_argument("--repeats", type=int, default=20, help="重复随机划分次数")
    parser.add_argument("--neighbors", "-k", type=int, default=3, help="KNN 的 K 值")
    parser.add_argument("--test-size", type=float, default=0.5, help="测试集比例")
    parser.add_argument("--seed", type=int, default=42, help="首个随机种子；第 i 次使用 seed+i")
    parser.add_argument("--balance-min", action="store_true", help="按最小类别数随机下采样")
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULT_OUTPUT, help="CSV 结果目录")
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL_OUTPUT, help="最佳模型目录")


def add_tsne_arguments(parser: argparse.ArgumentParser) -> None:
    """为 tsne 子命令添加可视化参数。"""
    parser.add_argument("files", nargs="*", type=Path, help="TDPE 或 SCR-TDPE 特征 NPZ 文件")
    parser.add_argument("--perplexity", type=float, default=30.0, help="t-SNE perplexity")
    parser.add_argument("--seed", type=int, default=42, help="t-SNE 随机种子")
    parser.add_argument("--output", type=Path, default=DEFAULT_FIGURE_OUTPUT, help="图片和坐标输出目录")
    parser.add_argument("--title", default=None, help="图片标题；默认根据数据集和方法生成")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析统一脚本的子命令和参数。"""
    parser = argparse.ArgumentParser(
        description="CWRU/HUST/SEU 的 TDPE、SCR-TDPE、KNN 和 t-SNE 一体化工具"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare", help="读取原始数据、分段并计算 TDPE")
    add_prepare_arguments(prepare_parser)

    scr_parser = subparsers.add_parser("scr", help="从 *_segments.npz 计算 SCR-TDPE")
    add_scr_arguments(scr_parser)

    evaluate_parser = subparsers.add_parser("evaluate", help="重复 KNN 评估特征")
    add_evaluate_arguments(evaluate_parser)

    tsne_parser = subparsers.add_parser("tsne", help="生成 t-SNE 图和二维坐标")
    add_tsne_arguments(tsne_parser)

    subparsers.add_parser("self-test", help="运行核心计算自检")
    return parser.parse_args(argv)


def run_self_test() -> None:
    """运行不依赖外部数据集的快速自检。"""
    signal = np.sin(np.linspace(0.0, 20.0, 128)) + 0.05 * np.cos(np.arange(128))
    matrix = probability_matrix(signal, grid_density=5)
    assert matrix is not None and matrix.shape == (5, 5)
    assert np.isclose(matrix.sum(), 1.0)

    baseline_value = tdpe(signal, grid_density=5)
    scr_value = scr_tdpe(signal, grid_density=5)
    assert np.isfinite(baseline_value)
    assert np.isfinite(scr_value)
    assert 0.0 <= scr_value <= 1.0

    segments = np.vstack([signal, signal * 0.8])
    tdpe_features = extract_tdpe_features(segments, max_scale=2, grid_density=5)
    scr_features = extract_scr_tdpe_features(
        segments, max_scale=2, grid_density=5
    )
    assert tdpe_features.shape == (2, 2)
    assert scr_features.shape == (2, 2)
    assert np.isfinite(tdpe_features).all()
    assert np.isfinite(scr_features).all()

    print("SELF-TEST: PASS")
    print(f"P shape: {matrix.shape}, P sum: {matrix.sum():.12f}")
    print(f"TDPE: {baseline_value:.15f}")
    print(f"SCR-TDPE: {scr_value:.15f}")
    print(f"TDPE feature shape: {tdpe_features.shape}")
    print(f"SCR feature shape: {scr_features.shape}")


def main(argv: list[str] | None = None) -> None:
    """统一命令行入口。"""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)

    if args.command == "self-test":
        run_self_test()
        return

    if args.command == "prepare":
        selected = ["cwru", "hust", "seu"] if args.dataset == "all" else [args.dataset]
        for name in selected:
            try:
                run_prepare_dataset(name, args)
            except Exception as exc:
                print(f"[{name}] skipped: {exc}")
        return

    if args.command == "scr":
        if args.segments_file is not None:
            run_scr_dataset("custom", args)
            return
        selected = ["cwru", "hust", "seu"] if args.dataset == "all" else [args.dataset]
        for name in selected:
            try:
                run_scr_dataset(name, args)
            except Exception as exc:
                print(f"[{name}] skipped: {exc}")
        return

    if args.command == "evaluate":
        files = args.files or [Path("processed/hust_tdpe_features.npz")]
        for path in files:
            evaluate_file(path, args)
        return

    if args.command == "tsne":
        files = args.files or [Path("processed/hust_tdpe_features.npz")]
        for path in files:
            plot_file(path, args)
        return

    raise ValueError(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
