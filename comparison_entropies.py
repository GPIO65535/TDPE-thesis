"""AE / SE / PE / DE 对比熵实现。

参数设置与 TDPE 论文（Two-dimensional pattern entropy for bearing fault
diagnosis, Chaos Solitons and Fractals 209 (2026) 118558）Table 1 一致：

    AE  m=2  r=0.15
    SE  m=2  r=0.15
    PE  m=4
    DE  c=6  m=4

所有函数输入一维浮点信号，输出单个浮点熵值；在长度过短或退化输入时
返回 0.0，保证批量仿真不会出现 NaN 导致绘图断裂。

依赖：numpy、scipy。
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtr


# ---------------------------------------------------------------------------
# 1. 近似熵 AE
# ---------------------------------------------------------------------------

def _count_within_r(templates: np.ndarray, r: float) -> np.ndarray:
    """逐模板统计 Chebyshev 距离 <= r 的其它模板个数（不含自身）。

    分块计算 ``cdist``，峰值内存为 ``chunk * n`` 而不是 ``n * n``，
    使 N=5000 的长信号长度扫描也不会耗尽内存。
    """
    n = templates.shape[0]
    counts = np.zeros(n, dtype=np.int64)
    if n == 0:
        return counts
    chunk = 512
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        block = templates[start:stop]
        distances = cdist(block, templates, metric="chebyshev")
        rows = np.arange(block.shape[0])
        distances[rows, start + rows] = np.inf  # 排除自身匹配
        counts[start:stop] = np.sum(distances <= r, axis=1)
    return counts


def _match_log_mean(templates: np.ndarray, r: float) -> float:
    """计算 ``mean(log(C_i / (N-m+1)))``，即 ApEn 的 phi 项。

    ``C_i`` 是第 i 个模板在 Chebyshev 距离 <= r 内的模板个数（含自身）。
    """
    n = templates.shape[0]
    if n == 0:
        return 0.0
    counts_others = _count_within_r(templates, r)
    counts = (counts_others + 1.0).astype(float)
    return float(np.mean(np.log(counts / n)))


def approximate_entropy(
    x: np.ndarray,
    m: int = 2,
    r: float = 0.15,
    r_as_fraction_of_std: bool = True,
) -> float:
    """近似熵 ApEn(m, r)。

    参数
    ----
    x : array-like
        一维信号。
    m : int
        嵌入维数，论文默认 2。
    r : float
        容差阈值；``r_as_fraction_of_std=True`` 时按 ``r * std(x)`` 计算，
        否则直接作为绝对阈值。
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    n_points = x.size
    if n_points <= m + 1:
        return 0.0
    threshold = r * float(np.std(x)) if r_as_fraction_of_std else r
    if threshold <= 0:
        return 0.0

    templates_m = np.stack(
        [x[i : i + m] for i in range(n_points - m + 1)]
    )
    templates_m1 = np.stack(
        [x[i : i + m + 1] for i in range(n_points - m)]
    )
    phi_m = _match_log_mean(templates_m, threshold)
    phi_m1 = _match_log_mean(templates_m1, threshold)
    return float(phi_m - phi_m1)


# ---------------------------------------------------------------------------
# 2. 样本熵 SE
# ---------------------------------------------------------------------------

def _count_matches(templates: np.ndarray, r: float) -> int:
    """统计模板两两 Chebyshev 距离 <= r 的配对数量（不含自身）。"""
    counts = _count_within_r(templates, r)
    # 每对 (i, j) 被 i 和 j 各计一次，配对数为计数总和的一半。
    return int(counts.sum()) // 2


def sample_entropy(
    x: np.ndarray,
    m: int = 2,
    r: float = 0.15,
    r_as_fraction_of_std: bool = True,
) -> float:
    """样本熵 SampEn(m, r)。

    返回 ``-ln(A/B)``，其中 A 是 m+1 维模板匹配数、B 是 m 维模板匹配数。
    任一匹配数为 0 时返回 0.0（论文实验信号较长，正常不会触发）。
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    n_points = x.size
    if n_points <= m + 1:
        return 0.0
    threshold = r * float(np.std(x)) if r_as_fraction_of_std else r
    if threshold <= 0:
        return 0.0

    templates_m = np.stack([x[i : i + m] for i in range(n_points - m)])
    templates_m1 = np.stack(
        [x[i : i + m + 1] for i in range(n_points - m - 1)]
    )
    b_count = _count_matches(templates_m, threshold)
    a_count = _count_matches(templates_m1, threshold)
    if b_count == 0 or a_count == 0:
        return 0.0
    return float(-math.log(a_count / b_count))


# ---------------------------------------------------------------------------
# 3. 排列熵 PE
# ---------------------------------------------------------------------------

def permutation_entropy(
    x: np.ndarray,
    m: int = 4,
    delay: int = 1,
) -> float:
    """排列熵 PE(m, delay)，按 ``log(m!)`` 归一化到 [0, 1]。"""
    x = np.asarray(x, dtype=float).reshape(-1)
    n_points = x.size
    if n_points <= m * delay:
        return 0.0
    patterns = np.stack(
        [x[i : i + m * delay : delay] for i in range(n_points - (m - 1) * delay)]
    )
    orders = np.argsort(patterns, axis=1)
    _, counts = np.unique(orders, axis=0, return_counts=True)
    probabilities = counts.astype(float) / counts.sum()
    entropy = -np.sum(probabilities * np.log(probabilities))
    return float(entropy / math.log(math.factorial(m)))


# ---------------------------------------------------------------------------
# 4. 色散熵 DE
# ---------------------------------------------------------------------------

def dispersion_entropy(
    x: np.ndarray,
    c: int = 6,
    m: int = 4,
    delay: int = 1,
) -> float:
    """色散熵 DE(c, m, delay)（Rostaghi & Azami 2016，未归一化）。

    NCDF 映射到 (0,1) 后线性量化到 1..c 个类，再统计长度 m 的色散模式
    的 Shannon 熵（自然对数，单位 nat）。
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    n_points = x.size
    if n_points <= m * delay:
        return 0.0
    std = float(np.std(x))
    if std <= 0:
        return 0.0
    mapped = ndtr((x - float(np.mean(x))) / std)
    classes = np.round(mapped * c + 0.5)
    classes = np.clip(classes, 1, c).astype(int)

    patterns = np.stack(
        [classes[i : i + m * delay : delay] for i in range(n_points - (m - 1) * delay)]
    )
    _, counts = np.unique(patterns, axis=0, return_counts=True)
    probabilities = counts.astype(float) / counts.sum()
    return float(-np.sum(probabilities * np.log(probabilities)))


# ---------------------------------------------------------------------------
# 5. 指标注册表（供 Section 3 仿真脚本使用）
# ---------------------------------------------------------------------------

def make_metric_functions(grid_density: int = 15) -> dict[str, callable]:
    """返回 {指标名: fn(signal)->float} 字典，参数与 TDPE 论文一致。

    为避免闭包陷阱，TDPE/SCR-TDPE 使用 ``functools.partial``。
    """
    from functools import partial

    from scr_tdpe_unified import scr_tdpe, tdpe

    return {
        "TDPE": partial(tdpe, grid_density=grid_density),
        "SCR-TDPE": partial(scr_tdpe, grid_density=grid_density),
        "AE": lambda x: approximate_entropy(x),
        "SE": lambda x: sample_entropy(x),
        "PE": lambda x: permutation_entropy(x),
        "DE": lambda x: dispersion_entropy(x),
    }


if __name__ == "__main__":
    rng = np.random.default_rng(20260816)
    noise = rng.normal(0.0, 1.0, 2048)
    period = np.sin(2.0 * np.pi * np.arange(2048) / 12.0)
    print("AE(noise) =", round(approximate_entropy(noise), 6))
    print("SE(noise) =", round(sample_entropy(noise), 6))
    print("PE(noise) =", round(permutation_entropy(noise), 6))
    print("PE(period)=", round(permutation_entropy(period), 6))
    print("DE(noise) =", round(dispersion_entropy(noise), 6))
    print("DE(const) =", round(dispersion_entropy(np.ones(500)), 6))
    print("SE(const) =", round(sample_entropy(np.ones(500)), 6))
    print("AE(const) =", round(approximate_entropy(np.ones(500)), 6))
