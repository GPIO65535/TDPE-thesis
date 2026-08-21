import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import ndtr


DEFAULT_ROOT = Path(r"C:\Users\weichengbing\Desktop\论文")
DEFAULT_OUTPUT = Path("processed")
SEGMENT_LENGTH = 2048
MAX_SEGMENTS_PER_CLASS = 200
TDPE_MAX_SCALE = 10
TDPE_GRID_DENSITY = 15


def to_signal_array(values):
    signal = np.asarray(values, dtype=float)
    if signal.size == 0:
        raise ValueError("signal has no numeric values")
    return signal


def make_segments(signal, length=SEGMENT_LENGTH, step=None, max_segments=MAX_SEGMENTS_PER_CLASS):
    if step is None:
        step = length
    signal = np.asarray(signal, dtype=float).reshape(-1)
    segments = []
    for start in range(0, signal.size - length + 1, step):
        segments.append(signal[start : start + length])
        if max_segments is not None and len(segments) >= max_segments:
            break
    if not segments:
        raise ValueError(f"not enough data to make one segment of length {length}")
    return np.asarray(segments, dtype=float)


def coarse_grain(signal, scale):
    if scale < 1:
        raise ValueError("scale must be >= 1")
    signal = np.asarray(signal, dtype=float).reshape(-1)
    usable = signal.size // scale * scale
    if usable < scale:
        raise ValueError(f"signal length {signal.size} is too short for scale {scale}")
    return signal[:usable].reshape(-1, scale).mean(axis=1)


def _standard_normal_map(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    std = values.std()
    if std > 0:
        values = (values - values.mean()) / std
    else:
        values = values - values.mean()
    return ndtr(values)


def _two_dimensional_difference_points(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size < 3:
        return np.empty((0, 2), dtype=float)
    x_axis = values[1:-1] - values[:-2]
    y_axis = values[2:] - values[1:-1]
    return np.column_stack((x_axis, y_axis))


def _time_frequency_difference_points(signal):
    signal = np.asarray(signal, dtype=float).reshape(-1)
    if signal.size < 3:
        return np.empty((0, 2), dtype=float)

    spectrum = np.fft.fft(signal)#第一步
    magnitude_spectrum = np.abs(spectrum)#第二步

    mapped_time = _standard_normal_map(signal)
    mapped_frequency = _standard_normal_map(magnitude_spectrum)#第三步

    time_points = _two_dimensional_difference_points(mapped_time)
    frequency_points = _two_dimensional_difference_points(mapped_frequency)
    return np.vstack((time_points, frequency_points))#第四步


def tdpe(signal, grid_density=TDPE_GRID_DENSITY):
    signal = np.asarray(signal, dtype=float).reshape(-1)
    if signal.size < 3:
        return 0.0

    points = _time_frequency_difference_points(signal)
    if points.size == 0:
        return 0.0

    hist, _, _ = np.histogram2d(
        points[:, 0],
        points[:, 1],
        bins=grid_density,
        range=[[-1.0, 1.0], [-1.0, 1.0]],#第五步
    )
    probabilities = hist.reshape(-1) / points.shape[0]
    probabilities = probabilities[probabilities > 0]#第六步
    entropy = -np.sum(probabilities * np.log(probabilities))
    return float(entropy / (2.0 * np.log(grid_density)))#第七步


def extract_tdpe_features(segments, max_scale=TDPE_MAX_SCALE, grid_density=TDPE_GRID_DENSITY):
    features = np.zeros((segments.shape[0], max_scale), dtype=float)
    for row, segment in enumerate(segments):
        for scale in range(1, max_scale + 1):
            features[row, scale - 1] = tdpe(coarse_grain(segment, scale), grid_density)
    return features


def read_cwru_mat_signal(path, channel="DE_time"):
    mat = loadmat(str(path))
    candidates = [
        key
        for key in mat
        if not key.startswith("__") and key.endswith(channel) and np.asarray(mat[key]).size > 0
    ]
    if not candidates:
        raise ValueError(f"no variable ending with {channel!r} in {path}")
    return to_signal_array(mat[candidates[0]])


def _split_numeric_row(line):
    if "," in line:
        parts = [part for part in line.strip().split(",") if part.strip()]
    else:
        parts = line.strip().split()
    values = []
    for part in parts:
        try:
            values.append(float(part))
        except ValueError:
            return []
    return values


def read_data_block_signal(path, channel_index):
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


def read_hust_xls_signal(path, channel_index=2):
    return read_data_block_signal(path, channel_index=channel_index)


def read_seu_csv_signal(path, channel_index=1):
    return read_data_block_signal(path, channel_index=channel_index)


def _merge_class_segments(class_specs, segment_length, step, max_segments):
    all_segments = []
    labels = []
    label_names = []
    counts = {}

    for label_id, (label_name, reader) in enumerate(class_specs):
        signal = reader()
        segments = make_segments(signal, length=segment_length, step=step, max_segments=max_segments)
        all_segments.append(segments)
        labels.extend([label_id] * len(segments))
        label_names.append(label_name)
        counts[label_name] = len(segments)

    return np.vstack(all_segments), np.asarray(labels, dtype=int), np.asarray(label_names), counts


def get_cwru_specs(base):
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


def prepare_cwru(root, segment_length, max_segments):
    base = Path(root) / "CWRU-dataset-main"
    step = segment_length // 2
    specs = get_cwru_specs(base)
    class_specs = [
        (name, lambda path=path: read_cwru_mat_signal(path, channel="DE_time")) for name, path in specs
    ]
    return _merge_class_segments(class_specs, segment_length, step, max_segments)


def prepare_hust(root, segment_length, max_segments):
    base = Path(root) / "HUST-dataset"
    step = segment_length // 2
    specs = [
        ("health", base / "H_30Hz.xls"),
        ("inner", base / "I_30Hz.xls"),
        ("outer", base / "O_30Hz.xls"),
        ("ball", base / "B_30Hz.xls"),
        ("combination", base / "C_30Hz.xls"),
    ]
    class_specs = [(name, lambda path=path: read_hust_xls_signal(path, channel_index=2)) for name, path in specs]
    return _merge_class_segments(class_specs, segment_length, step, max_segments)


def prepare_seu(root, segment_length, max_segments, seu_channel):
    base = Path(root) / "SEU-datasets-master" / "gearbox" / "bearingset"
    step = segment_length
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
    return _merge_class_segments(class_specs, segment_length, step, max_segments)


def save_dataset(name, output_dir, segments, labels, label_names, counts, args):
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
        segment_length=args.segment_length,
    )

    features = extract_tdpe_features(
        segments,
        max_scale=args.max_scale,
        grid_density=args.grid_density,
    )
    np.savez_compressed(
        feature_path,
        X=features,
        y=labels,
        labels=label_names,
        counts=np.asarray([counts[label] for label in label_names]),
        scales=np.arange(1, args.max_scale + 1),
        grid_density=args.grid_density,
    )

    return segment_path, feature_path, features


def run_dataset(name, args):
    preparers = {
        "cwru": lambda: prepare_cwru(args.root, args.segment_length, args.max_segments),
        "hust": lambda: prepare_hust(args.root, args.segment_length, args.max_segments),
        "seu": lambda: prepare_seu(args.root, args.segment_length, args.max_segments, args.seu_channel),
    }
    segments, labels, label_names, counts = preparers[name]()
    segment_path, feature_path, features = save_dataset(
        name, args.output, segments, labels, label_names, counts, args
    )
    print(f"[{name}] segments: {segments.shape}, saved to {segment_path}")
    print(f"[{name}] tdpe features: {features.shape}, saved to {feature_path}")
    print(f"[{name}] class counts: {counts}")


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare CWRU, HUST, and SEU bearing datasets for TDPE-KNN.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="dataset root folder")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="output folder")
    parser.add_argument(
        "--dataset",
        choices=["all", "cwru", "hust", "seu"],
        default="all",
        help="which dataset to process",
    )
    parser.add_argument("--segment-length", type=int, default=SEGMENT_LENGTH)
    parser.add_argument("--max-segments", type=int, default=MAX_SEGMENTS_PER_CLASS)
    parser.add_argument("--max-scale", type=int, default=TDPE_MAX_SCALE)
    parser.add_argument("--grid-density", type=int, default=TDPE_GRID_DENSITY)
    parser.add_argument("--seu-channel", type=int, default=1, help="zero-based numeric column index for SEU CSV data")
    return parser.parse_args()


def main():
    args = parse_args()
    selected = ["cwru", "hust", "seu"] if args.dataset == "all" else [args.dataset]
    for name in selected:
        try:
            run_dataset(name, args)
        except Exception as exc:
            print(f"[{name}] skipped: {exc}")


if __name__ == "__main__":
    main()





