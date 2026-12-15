"""统一拟合流程：泰勒展开一阶/二阶导数范围 → 2^n 整数缩放 → 区间 0..2^d2-1。

沿用 fp16_function_workspace 的思路（generate_coefficients.py / sqrt/search.py）：
- 每段 [a_i, a_i + 2^-d1)，段内 t = 0..2^(10-d1)-1（ULP 计数），
  P(t) = C0 + t1·(C1 + C2·t2)（一阶/二阶项合并，Horner 两次乘法）；
- C1 = f'(a)·2^-10、C2 = f''(a)/2·2^-20（泰勒展开系数）；
- 先取一阶/二阶导数系数的全域范围（max|C1|、max|C2|），按 2^n（n 整数）缩放，
  使整数码值落在 0..2^d2-1（d2 = 系数整数位宽）；
- C0 限定 FP16，m1/m2 按运行时取位规则（LOD 后 c1_len / c2_len 位截取，
  合并求值 P = C0 + t1·(C1 + C2·t2)，见 exp.eval_coeff_poly）重新搜索最优；
- 目标函数可选（objective）："max" = 最小化最大误差（默认，原行为），
  "rms" = 最小化均方根误差（平均误差更优时可切换）；两者都以最大误差作平局裁决；
- 搜索采用完整枚举（分块向量化），保证最优（原脚本为必要条件剪枝）。
"""

from dataclasses import dataclass

import numpy as np

U = 2.0 ** -10          # FP16 尾数 1 ulp
DOMAIN_BITS = 10        # 尾数 10 位


def _fp16(x):
    return np.asarray(x, dtype=np.float64).astype(np.float16).astype(np.float64)


def truncate_top(t: np.ndarray, bits: int) -> np.ndarray:
    """运行时 LOD 取位规则：t 截取（第一个 1 + 其后 bits 位）= 保留最高 bits+1 位。"""
    if bits <= 0:
        return np.zeros_like(t)
    out = t.astype(np.int64).copy()
    shift = np.maximum(0, np.floor(np.log2(np.maximum(out, 1))).astype(np.int64) - bits)
    return (out >> shift) << shift


@dataclass(frozen=True)
class FitResult:
    rows: list          # list[CoeffRow]（snn_ops.exp.CoeffRow）
    max_error: float
    scale1: int         # C1 = c1_int × 2^-scale1
    scale2: int         # C2 = c2_int × 2^-scale2
    objective: str = "max"
    rms_error: float = 0.0


def _derivative_ranges(func, d1: int, domain):
    """泰勒系数范围：max|C1| = max|f'|·U，max|C2| = max|f''/2|·U²（数值估计）。"""
    lo, hi = domain
    xs = np.linspace(lo, hi, 1 << DOMAIN_BITS, endpoint=False)
    ys = func(xs)
    h = U
    d1f = (func(xs + h) - func(xs - h)) / (2 * h)
    d2f = (func(xs + h) - 2 * ys + func(xs - h)) / (h * h)
    return float(np.max(np.abs(d1f)) * U), float(np.max(np.abs(d2f)) * 0.5 * U * U)


def fit_quadratic(func, d1: int, d2: int, c1_len: int, c2_len: int,
                  domain=(0.0, 1.0), objective: str = "max") -> FitResult:
    """对 func 在 domain 上做分段二次拟合，返回每段 CoeffRow。

    参数语义与用户约定一致：D=[d1,d2]，d1 选段、d2 系数整数位宽（区间缩放到
    0..2^d2-1），c1_len/c2_len 为一次项、二次项取位长度。
    objective："max"（最小化最大误差，默认）或 "rms"（最小化均方根误差）。
    """
    from .exp import CoeffRow

    if objective not in ("max", "rms"):
        raise ValueError(f"objective 只能是 'max' 或 'rms'，得到 {objective!r}")

    d1, d2 = int(d1), int(d2)
    segs = 1 << d1
    width = DOMAIN_BITS - d1
    n_t = 1 << width
    t = np.arange(n_t, dtype=np.int64)
    t1 = truncate_top(t, c1_len)      # 一次项取位（LOD 规则）
    t2 = truncate_top(t, c2_len)      # 二次项取位

    max_c1, max_c2 = _derivative_ranges(func, d1, domain)
    levels = (1 << d2) - 1
    # 2^n 整数缩放：n 取满足 max·2^n ≤ 2^d2-1 的最大整数
    scale1 = int(np.floor(np.log2(levels / max_c1))) if max_c1 > 0 else 0
    scale2 = int(np.floor(np.log2(levels / max_c2))) if max_c2 > 0 else 0
    s1, s2 = 2.0 ** -scale1, 2.0 ** -scale2

    lo, hi = domain
    mid_x = (lo + hi) / 2
    h = U
    d1_mid = float(func(np.array([mid_x + h]))[0] - func(np.array([mid_x - h]))[0]) / (2 * h)
    d2_mid = float(func(np.array([mid_x + h]))[0] - 2 * func(np.array([mid_x]))[0]
                   + func(np.array([mid_x - h]))[0]) / (h * h)
    sign1 = -1 if d1_mid < 0 else 1          # C1 固定符号（倒数为负、指数/根号为正）
    sign2 = -1 if d2_mid < 0 else 1          # C2 固定符号（根号为负、指数/倒数为正）
    rows, max_err, rms_acc = [], 0.0, 0.0
    for seg in range(segs):
        a = lo + (hi - lo) * seg / segs
        f = func(a + t * U)
        # 完整枚举 (m1, m2)，块向量化；评估 = 运行时取位规则下的误差
        best = None
        for m2 in range(levels + 1):
            c2 = sign2 * m2 * s2
            q = c2 * (t1.astype(np.float64) * t2.astype(np.float64)) - f   # 二阶项合并输入 t1·t2
            m1s = np.arange(levels + 1, dtype=np.float64)
            c1s = sign1 * m1s * s1
            r = c1s[:, None] * t1.astype(np.float64)[None, :] + q[None, :]
            rmin = r.min(axis=1)
            rmax = r.max(axis=1)
            half = (rmax - rmin) / 2
            mid = (rmax + rmin) / 2
            if objective == "max":
                c0 = _fp16(-mid)
                err = half + np.abs(c0 + mid)
                rms = np.sqrt(np.mean((r + c0[:, None]) ** 2, axis=1))
                j = int(np.argmin(err))
                cand = (float(err[j]), float(rms[j]), float(c0[j]), int(j), m2)
            else:   # "rms"：c0 候选 = -mean 的 FP16 邻域 + minimax 解（兼顾 max）
                mean_r = r.mean(axis=1)
                c0_cand = np.stack([
                    _fp16(-mid),
                    _fp16(-mean_r),
                    _fp16(-mean_r * (1 - 2.0 ** -11)),
                    _fp16(-mean_r * (1 + 2.0 ** -11)),
                ], axis=1)                       # [n_m1, 4]
                resid = r[:, None, :] + c0_cand[:, :, None]      # [n_m1, 4, n_t]
                rms = np.sqrt(np.mean(resid ** 2, axis=2))
                maxe = np.abs(resid).max(axis=2)
                order = np.lexsort((maxe.ravel(), rms.ravel()))   # rms 主序，max 平局裁决
                flat = order[0]
                jm, kc = divmod(int(flat), c0_cand.shape[1])
                cand = (float(maxe[jm, kc]), float(rms[jm, kc]),
                        float(c0_cand[jm, kc]), int(jm), m2)
            if best is None:
                best = cand
            elif ((cand[1], cand[0]) < (best[1], best[0])) if objective == "rms" \
                    else (cand[0] < best[0]):
                best = cand
        err, rms_v, c0, m1, m2 = best
        rows.append(CoeffRow(c0=c0, c1_int=int(sign1) * m1, c2_int=int(sign2) * m2,
                             scale1=scale1, scale2=scale2))
        max_err = max(max_err, err)
        rms_acc = max(rms_acc, rms_v)
    return FitResult(rows=rows, max_error=max_err, scale1=scale1, scale2=scale2,
                     objective=objective, rms_error=rms_acc)
