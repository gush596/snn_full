"""除法（倒数）—— D 列表 1 / 2 元素两种模式，与 exp 同构。

输入任意正数 x，frexp 归一化到尾数 m ∈ [1,2)：x = m·2^(e-1)，1/x = (1/m)·2^(1-e)。

- **1 元素 [d1]**：执行原指数查表方案，包含进位操作（复用 exp.exp_address 的
  地址 + 进位语义）：表项 = 2/(1+i/2^d1) 的尾数域（5 位表精度，同 exp 表约定）。
- **2 元素 [d1, d2]**：查找系数表（C0/c1/c2），类似乘法 LOD 找后面第一个 1，
  按 c1_len / c2_len 指定位宽取位（一次项移 2^(w-1-p)、二次项移 2^(2(w-1-p))）。
  拟合见 fitting.fit_quadratic（倒数 C1 ≤ 0、C2 ≥ 0 固定符号）。
"""

import numpy as np

from .bitutils import f16_from_bits, f16_round_half_up, f16_to_bits
from .exp import eval_coeff_poly, exp_address


def _lut_table(d1: int) -> np.ndarray:
    """2/(1+i/2^d1) 的 FP16 尾数域表（5 位表精度；i=0 表值 2.0 由归一化进位处理）。"""
    return np.array([int(round((2.0 / (1.0 + i / (1 << d1)) - 1.0) * 32.0)) << 5
                     for i in range(1 << d1)], dtype=np.int32)


def reciprocal_lut(x: float, d1: int = 2, style: str = "v2") -> float:
    """1 元素模式：查表 + 进位，返回 1/x 的 FP16 近似（输出舍入 FP16）。"""
    frac, e = np.frexp(x)                    # x = frac·2^e, frac ∈ [0.5,1)
    frac, e = float(frac), int(e)
    m = frac + frac                         # m ∈ [1,2)
    address, carry = exp_address(m - 1.0, d1, style)
    if carry:                               # m 就近舍入到 2 → 1/m = 0.5
        return float(np.ldexp(1.0, -e))
    if address == 0:                        # 表值 2.0 → 1/m = 1.0
        return float(np.ldexp(1.0, 1 - e))
    two_over = f16_from_bits((15 << 10) | int(_lut_table(d1)[address]))   # 2/m ∈ [1,2)
    return f16_round_half_up(float(np.ldexp(two_over, -e)))   # 1/x = (2/m)·2^-e


def reciprocal_coeff(x: float, rows, d1: int, d2: int, c1_len: int, c2_len: int) -> float:
    """2 元素模式：系数表 + LOD 取位，返回 1/x 的 FP16 近似（输出舍入 FP16）。"""
    frac, e = np.frexp(x)
    frac, e = float(frac), int(e)
    m = frac + frac
    m_bits = f16_to_bits(m)
    if m_bits == 0x4000:                    # FP16 尾数舍入到 2
        return float(np.ldexp(1.0, -e))
    f_bits = m_bits & 0x3FF
    seg = f_bits >> (10 - d1)
    rest_bits = f"{f_bits & ((1 << (10 - d1)) - 1):0{10 - d1}b}"
    value = eval_coeff_poly(rows[seg], rest_bits, c1_len, c2_len)   # ≈ 1/m ∈ (0.5, 1]
    return f16_round_half_up(float(np.ldexp(value, 1 - e)))
