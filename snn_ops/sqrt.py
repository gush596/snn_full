"""根号 —— D 列表 1 / 2 元素两种模式 + 两种缩放选择。

输入 x > 0，按 4 的幂缩放到 [1,4)：x = y·4^k，y ∈ [1,4)，sqrt(x) = sqrt(y)·2^k。

**两种缩放选择（SqrtConfig.scale_mode）**：
- "x2"（原方法二）：两个区间都缩放到 [1,2)：y ∈ [2,4) 时用 y/2 的系数计算，
  结果乘固定值 √2（FP16 常数 181/128）。D1 位读取 = 缩放尾数高 D1 位。
- "x4"（原方法一）：缩放到 [1,4)，**D1 位从指数位末尾读取（包含指数位最后一位）**：
  地址 = [指数位 LSB, 尾数高 D1-1 位]，t = 剩余 11-D1 位，每段独立系数。

**两种 D 列表模式**（同 exp）：
- 1 元素 [d1]：查表 + 进位（原指数查表方案）：表项 = sqrt(网格点) 尾数域（5 位表精度）。
- 2 元素 [d1, d2]：系数表 + LOD 取位（一次项移 2^(w-1-p)、二次项移 2^(2(w-1-p))）。
"""

import numpy as np

from .bitutils import f16_from_bits, f16_round_half_up, f16_to_bits
from .exp import eval_coeff_poly, exp_address

SQRT2_FP16 = 181.0 / 128.0      # FP16 可表示的 √2 常数（原方法二）


def _normalize4(x: float):
    """x → (y_bits, k)：y = FP16(x·4^-k) ∈ [1,4) 的位模式，sqrt(x) = sqrt(y)·2^k。"""
    if x <= 0:
        raise ValueError("根号输入必须为正")
    frac, e = np.frexp(x)                    # x = frac·2^e
    frac, e = float(frac), int(e)
    k = (e - 1) // 2                        # e-2k ∈ {1, 2}
    y = frac * (2.0 ** (e - 2 * k))         # ∈ [1,4)
    y_bits = f16_to_bits(y)
    if ((y_bits >> 10) & 0x1F) == 17:       # FP16 舍入到 4.0 → 归一化进位
        return 0x3C00, k + 1
    return y_bits, k


def _lut_table(d1: int, half_bits: int) -> np.ndarray:
    """sqrt(网格点) 的 FP16 尾数域表（5 位表精度）。half_bits：网格点小数位数。"""
    return np.array([int(round((np.sqrt(1.0 + i / (1 << half_bits)) - 1.0) * 32.0)) << 5
                     for i in range(1 << d1)], dtype=np.int32)


def sqrt_lut(x: float, d1: int = 2, scale_mode: str = "x4", style: str = "v2") -> float:
    """1 元素模式：查表 + 进位（输出舍入 FP16）。"""
    y_bits, k = _normalize4(x)
    e_field = (y_bits >> 10) & 0x1F
    mant = y_bits & 0x3FF
    if scale_mode == "x2":
        z = f16_from_bits((15 << 10) | mant)      # 缩放到 [1,2)
        address, carry = exp_address(z - 1.0, d1, style)
        if carry:
            value = 1.0 + round((np.sqrt(2.0) - 1.0) * 32.0) / 32.0   # z 就近到 2：sqrt(2)
        else:
            value = f16_from_bits((15 << 10) | int(_lut_table(d1, d1)[address]))
        if e_field == 16:                           # y ∈ [2,4)：乘固定 √2
            value *= SQRT2_FP16
    elif scale_mode == "x4":
        e0 = e_field & 1                            # 指数位最后一位（15→1, 16→0）
        half = d1 - 1
        j = mant >> (10 - half)
        address = (e0 << half) | j
        p = 1 - e0                                  # y = 2^p(1 + j/2^half + t·2^-10)
        base = (2.0 ** p) * (1.0 + j / (1 << half))
        value = float(np.sqrt(base))                # 网格点处 sqrt（5 位表精度）
        value = 1.0 + round((value - 1.0) * 32.0) / 32.0
    else:
        raise ValueError(f"未知缩放模式 {scale_mode!r}")
    return f16_round_half_up(float(np.ldexp(value, k)))


def sqrt_coeff(x: float, rows, d1: int, d2: int, c1_len: int, c2_len: int,
               scale_mode: str = "x4") -> float:
    """2 元素模式：系数表 + LOD 取位（输出舍入 FP16）。"""
    y_bits, k = _normalize4(x)
    e_field = (y_bits >> 10) & 0x1F
    mant = y_bits & 0x3FF
    if scale_mode == "x2":
        seg = mant >> (10 - d1)
        rest_bits = f"{mant & ((1 << (10 - d1)) - 1):0{10 - d1}b}"
        value = eval_coeff_poly(rows[seg], rest_bits, c1_len, c2_len)   # ≈ sqrt(z), z∈[1,2)
        if e_field == 16:
            value *= SQRT2_FP16
    elif scale_mode == "x4":
        e0 = e_field & 1
        half = d1 - 1
        j = mant >> (10 - half)
        address = (e0 << half) | j
        rest_bits = f"{mant & ((1 << (10 - half)) - 1):0{10 - half}b}"
        value = eval_coeff_poly(rows[address], rest_bits, c1_len, c2_len)  # ≈ sqrt(y)
    else:
        raise ValueError(f"未知缩放模式 {scale_mode!r}")
    return f16_round_half_up(float(np.ldexp(value, k)))
