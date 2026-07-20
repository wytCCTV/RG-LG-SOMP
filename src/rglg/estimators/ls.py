"""最小二乘（LS）家族。

三个函数，从底层到应用：
1. `least_squares`  —— 在给定子字典的列空间上求 min ||A_sub X - Y||_F。
   这是整个项目最核心的原子操作：OMP/SOMP 每确定一次支持就调它估计增益、
   oracle 上界和「最终全导频重估」也都调它。
2. `scatter_to_full`—— 把支持上的系数散射回完整 G 维（其余置零）。
3. `dft_ls`         —— 不利用稀疏的 LS 基线（在整数抽头字典上直接 LS）。
4. `oracle_support_ls` —— 给定真值支持的 LS，提供精度上界。

数学背景（《需自己推导》未列，但值得理解）：
    最小二乘 min_X ||A X - Y||^2 的正规方程解是 X = (A^H A)^{-1} A^H Y。
    但直接求逆在 A 病态时数值不稳，因此这里统一用基于 SVD 的 `np.linalg.lstsq`，
    它对秩亏/病态更稳健，并能顺带给出奇异值（用来算条件数，供 SOMP 门控）。
"""

from __future__ import annotations

import numpy as np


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


def dft_ls(Y: np.ndarray, A_int: np.ndarray) -> np.ndarray:
    """DFT-LS 基线：在**整数抽头**延迟字典 `A_int` (Np×L) 上直接做 LS。

    这对应经典的「导频 LS + IDFT 截断」信道估计：不假设稀疏，把有效时延
    窗口内的每个整数抽头都当未知数一起解。当真信道稀疏、导频数 Np 有限时，
    它会把噪声摊到所有抽头上，因此 **OMP/SOMP 应当优于它**——这正是稀疏
    方法的价值所在，也是 E0 的对照基准。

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
