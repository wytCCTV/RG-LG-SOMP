"""最小二乘（LS）家族。

五个函数，从底层到应用：
1. `least_squares`  —— 在给定子字典的列空间上求 min ||A_sub X - Y||_F。
   这是整个项目最核心的原子操作：OMP/SOMP 每确定一次支持就调它估计增益、
   oracle 上界和「最终全导频重估」也都调它。
2. `scatter_to_full`—— 把支持上的系数散射回完整 G 维（其余置零）。
3. `pilot_ls_interpolate` —— 导频点 LS 后在有符号频率轴上线性插值。
4. `dft_ls`         —— 在整数抽头字典上直接 LS 的诊断接口。
5. `oracle_support_ls` —— 给定真值支持的 LS，提供精度上界。

数学背景（《需自己推导》未列，但值得理解）：
    最小二乘 min_X ||A X - Y||^2 的正规方程解是 X = (A^H A)^{-1} A^H Y。
    但直接求逆在 A 病态时数值不稳，因此这里统一用基于 SVD 的 `np.linalg.lstsq`，
    它对秩亏/病态更稳健，并能顺带给出奇异值（用来算条件数，供 SOMP 门控）。
"""

from __future__ import annotations

import numpy as np

from rglg.signal.pilots import fft_bins_to_signed


def least_squares(
    A_sub: np.ndarray, Y: np.ndarray, return_condition: bool = False
):
    """求 min_X ||A_sub @ X - Y||_F 的最小二乘解。

    参数
    ----
    A_sub : (Np, k) complex
        子字典（通常是完整字典 A 的若干列）。
    Y : (Np,) 或 (Np, T) complex
        观测。支持单测量（1-D）与多测量 MMV（2-D，T 列共享同一 A_sub）。
    return_condition : bool
        若 True，额外返回 A_sub 的条件数（最大奇异值 / 最小奇异值）。
        条件数用于 SOMP 的病态门控：过大说明所选原子近乎共线，增益不可信。

    返回
    ----
    X : (k,) 或 (k, T) complex —— 各右端的系数。
    (可选) cond : float —— A_sub 的条件数。
    """
    # rcond=None：用机器精度阈值截断小奇异值（numpy 推荐写法，避免 FutureWarning）。
    # lstsq 一次可解多个右端（Y 的每一列），正好契合 MMV。
    X, _residuals, _rank, singular_values = np.linalg.lstsq(A_sub, Y, rcond=None)
    if return_condition:
        # 条件数 = σ_max / σ_min；σ_min≈0 说明列近乎线性相关（病态）。
        s = singular_values
        cond = float(s[0] / s[-1]) if s.size and s[-1] > 0 else np.inf
        return X, cond
    return X


def scatter_to_full(coef: np.ndarray, support: np.ndarray, G: int) -> np.ndarray:
    """把支持上的系数 `coef` 放回完整 G 维向量/矩阵，其余位置置零。

    coef 为 (k,) → 返回 (G,)；coef 为 (k, T) → 返回 (G, T)。
    """
    support = np.asarray(support, dtype=int)
    if coef.ndim == 1:
        h = np.zeros(G, dtype=complex)
        h[support] = coef
    else:
        h = np.zeros((G, coef.shape[1]), dtype=complex)
        h[support, :] = coef
    return h


def pilot_ls_interpolate(
    Y: np.ndarray,
    pilot_subcarriers: np.ndarray,
    pilot_symbols: np.ndarray,
    active_subcarriers: np.ndarray,
    nfft: int,
) -> np.ndarray:
    """逐导频 LS 后线性插值得到全 active-band CFR。

    对每个导频点先计算 ``H_p = Y_p / x_p``，再将 raw FFT bin
    转为 signed harmonic，按有符号频率排序后对 CFR 的实部和虚部
    分别做一维线性插值。输出行始终与 ``active_subcarriers``
    的输入顺序对齐；因此 raw bin 在 DC 处回绕不会改变语义。

    Parameters
    ----------
    Y : (Np,) or (Np, T) array_like
        导频接收值；二维输入表示 T 个共用导频位置与符号的块。
    pilot_subcarriers : (Np,) array_like of int
        NumPy raw FFT bin，每行与 ``Y`` 和 ``pilot_symbols`` 对齐。
    pilot_symbols : (Np,) array_like
        已知导频符号；必须有限且非零（本项目通常为单位模 QPSK）。
    active_subcarriers : (Na,) array_like of int
        要返回 CFR 的 raw FFT bin。导频必须是它的子集。
    nfft : int
        FFT 长度。

    Returns
    -------
    ndarray
        全 active-band CFR，形状为 ``(Na,)`` 或 ``(Na, T)``。

    Notes
    -----
    标准 comb 不一定同时包含 active band 的两个端点。缺失的边缘 bin
    使用最近两个导频作线性外推；导频跨度内仍使用分段线性插值。
    """
    if isinstance(nfft, (bool, np.bool_)):
        raise ValueError("nfft must be a positive integer")
    try:
        nfft_int = int(nfft)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("nfft must be a positive integer") from exc
    if nfft_int < 1 or nfft_int != nfft:
        raise ValueError("nfft must be a positive integer")

    def signed_bins(values: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
        raw = np.asarray(values)
        if raw.ndim != 1 or raw.size == 0:
            raise ValueError(f"{name} must be a non-empty one-dimensional array")
        try:
            signed = fft_bins_to_signed(raw, nfft_int)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must contain valid raw FFT bins") from exc
        raw_int = raw.astype(int, copy=False)
        if np.unique(raw_int).size != raw_int.size:
            raise ValueError(f"{name} must not contain duplicates")
        return raw_int, signed

    pilot_raw, pilot_signed = signed_bins(
        pilot_subcarriers, "pilot_subcarriers"
    )
    active_raw, active_signed = signed_bins(
        active_subcarriers, "active_subcarriers"
    )
    if not np.all(np.isin(pilot_raw, active_raw)):
        raise ValueError("pilot_subcarriers must be a subset of active_subcarriers")

    try:
        observations = np.asarray(Y, dtype=np.complex128)
        symbols = np.asarray(pilot_symbols, dtype=np.complex128)
    except (TypeError, ValueError) as exc:
        raise ValueError("Y and pilot_symbols must be numeric arrays") from exc
    if observations.ndim not in (1, 2):
        raise ValueError("Y must have shape (Np,) or (Np, T)")
    if observations.shape[0] != pilot_raw.size:
        raise ValueError("the leading dimension of Y must match pilot_subcarriers")
    if observations.ndim == 2 and observations.shape[1] == 0:
        raise ValueError("Y must contain at least one measurement vector")
    if symbols.ndim != 1 or symbols.size != pilot_raw.size:
        raise ValueError("pilot_symbols must match pilot_subcarriers")
    if not np.all(np.isfinite(observations)):
        raise ValueError("Y must contain only finite values")
    if not np.all(np.isfinite(symbols)):
        raise ValueError("pilot_symbols must contain only finite values")
    if np.any(np.abs(symbols) <= np.finfo(float).tiny):
        raise ValueError("pilot_symbols must be nonzero")

    pilot_cfr = observations / (
        symbols if observations.ndim == 1 else symbols[:, np.newaxis]
    )
    order = np.argsort(pilot_signed)
    xp = pilot_signed[order].astype(float)
    fp = pilot_cfr[order]

    def interpolate_with_linear_edges(values: np.ndarray) -> np.ndarray:
        target = active_signed.astype(float)
        interpolated = np.interp(target, xp, values)
        if xp.size < 2:
            return interpolated
        left = target < xp[0]
        if np.any(left):
            slope = (values[1] - values[0]) / (xp[1] - xp[0])
            interpolated[left] = values[0] + slope * (target[left] - xp[0])
        right = target > xp[-1]
        if np.any(right):
            slope = (values[-1] - values[-2]) / (xp[-1] - xp[-2])
            interpolated[right] = values[-1] + slope * (target[right] - xp[-1])
        return interpolated

    if observations.ndim == 1:
        real = interpolate_with_linear_edges(fp.real)
        imag = interpolate_with_linear_edges(fp.imag)
        return real + 1j * imag

    result = np.empty((active_raw.size, observations.shape[1]), dtype=complex)
    for column in range(observations.shape[1]):
        result[:, column] = interpolate_with_linear_edges(
            fp[:, column].real
        ) + 1j * interpolate_with_linear_edges(fp[:, column].imag)
    return result


def dft_ls(Y: np.ndarray, A_int: np.ndarray) -> np.ndarray:
    """在**整数抽头**字典 ``A_int`` (Np×L) 上直接做 LS。

    这个接口保留用于整数延迟字典诊断和向后兼容。只有在设计矩阵
    的约束与秩条件被明确满足时，它才可能与某种 DFT 时域估计同值。
    当 ``Np < L`` 时问题欠定，``np.linalg.lstsq`` 返回的是最小范数整数网格
    解；它**不等价于**经典的「导频点 LS + 频率插值/IDFT」基线，不应
    以后者名义解读实验结果。经典导频插值基线请用
    :func:`pilot_ls_interpolate`。

    `A_int` 由调用方用 `build_delay_dictionary(..., oversampling=1)` 构造。
    返回整数抽头系数 (L,) 或 (L, T)。
    """
    return least_squares(A_int, Y)


def oracle_support_ls(
    Y: np.ndarray, A: np.ndarray, support: np.ndarray
) -> np.ndarray:
    """给定**真值支持**，只在这些列上做 LS —— 精度上界（oracle）。

    任何「先估支持、再估增益」的算法，其精度都不可能超过「支持完全正确」时的
    这个 oracle。用它给 OMP/SOMP 的 NMSE 画一条「最好可能」参考线。

    返回散射回 G 维的完整估计 (G,) 或 (G, T)。
    """
    A_sub = A[:, np.asarray(support, dtype=int)]
    X = least_squares(A_sub, Y)
    return scatter_to_full(X, support, A.shape[1])
