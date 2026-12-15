"""指数近似（softmax 的 2^delta 计算）—— D 列表 1 / 2 元素两种模式。

输入 delta（FP16，[-16, 0]），拆分 n = floor(delta)、f = delta - n，
2^delta = 2^n × 2^f；输出直接组装 FP16：((n + carry + 15) << 10) | 尾数域。

**1 元素模式（D = [d1]）**：执行原指数查表方案，包含进位操作。
- 地址：(1+f) 的 FP16 舍入值取高 d1 位（v1 语义：FP16 舍入）；
  或 f 就近取 2^-d1 格点（v2 语义：中点向上）。
- 进位：舍入到 2（v1: FP16(1+f)==2.0；v2: 格点进位）。
- 表项：2^(i/2^d1) 的尾数域，5 位表精度（d1=2 时精确还原原 [0,6,13,22]<<5）。

**2 元素模式（D = [d1, d2]）**：查系数表（C0/c1/c2），类似乘法 LOD 找
剩余位第一个 1，按 c1_len / c2_len 指定位宽取 (1.t) 的一次项、二次项输入；
第一个 1 位置 p 决定移位：一次项移 2^(w-1-p)，二次项移 2^(2(w-1-p))（影响不同）。
求值时一阶/二阶项合并（Horner）：P = C0 + t1·(C1 + C2·t2)，只用两次乘法。
d2 = 系数整数位宽（拟合时区间缩放到 0..2^d2-1），t = 段内 ULP 计数。
"""

from dataclasses import dataclass
from math import floor

import numpy as np

from .bitutils import f16_from_bits, f16_to_bits

EXP_MIN = -16          # 低于 -16 直接下溢为 0（与原实现一致）
FP16_MIN_NORMAL_EXP = -14


# ---------------------------------------------------------------------------
# 1 元素模式：查表 + 进位
# ---------------------------------------------------------------------------

def lut_table(d1: int) -> np.ndarray:
    """2^(i/2^d1) 的 FP16 尾数域表（5 位表精度，<<5 入尾数域高 5 位）。"""
    return np.array([int(round((2.0 ** (i / (1 << d1)) - 1.0) * 32.0)) << 5
                     for i in range(1 << d1)], dtype=np.int32)


def exp_address(frac: float, d1: int = 2, style: str = "v2"):
    """fraction → (地址, 进位)。

    style="v1"：(1+f) FP16 舍入后取高 d1 位（原 softmax_v1）；
    style="v2"：f 就近取 2^-d1 格点、中点向上（原 softmax_v2 的四分位推广）。
    """
    if style == "v1":
        bits = f16_to_bits(1.0 + frac) & 0xFFFF
        if bits == 0x4000:                 # FP16(1+f) 舍入到 2
            return 0, 1
        return (bits >> (10 - d1)) & ((1 << d1) - 1), 0
    if style == "v2":
        bins = int(np.floor(frac * (1 << d1) + 0.5))
        return bins & ((1 << d1) - 1), bins >> d1
    raise ValueError(f"未知地址风格 {style!r}")


def encode_exp_lut(delta: float, d1: int = 2, style: str = "v2") -> float:
    """1 元素模式：查表 + 进位，返回 FP16 的 2^delta 近似。"""
    z = float(np.float16(max(delta, EXP_MIN)))
    n = int(np.floor(z))
    frac = z - n
    address, carry = exp_address(frac, d1, style)
    n += carry
    if n < FP16_MIN_NORMAL_EXP:
        return 0.0
    packed = ((n + 15) << 10) | int(lut_table(d1)[address])
    return f16_from_bits(packed & 0xFFFF)


# ---------------------------------------------------------------------------
# 2 元素模式：系数表 + LOD 取位
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CoeffRow:
    """一段的拟合系数：P(t) = C0 + t1·(C1 + C2·t2)（Horner，两次乘法）。

    c1_int / c2_int 为带符号整数码值（c1_len / c2_len 位），
    恢复比例为 2^-scale1 / 2^-scale2（纯 2 的幂移位）。
    """
    c0: float            # FP16 常数项
    c1_int: int          # 有符号
    c2_int: int          # 有符号
    scale1: int          # C1 = c1_int × 2^-scale1
    scale2: int          # C2 = c2_int × 2^-scale2


def _one_point(bits: str, width: int) -> float:
    """(1.t) 形式取位：bits 为第一个 1 之后的位串，截取 width 位，值 = 1.t̂。"""
    keep = bits[:width].ljust(width, '0')
    return 1.0 + int(keep, 2) / (1 << width)


def eval_coeff_poly(row: CoeffRow, rest_bits: str, c1_len: int, c2_len: int) -> float:
    """P = C0 + t1·(C1 + C2·t2)，一阶/二阶项合并求值（Horner），只用两次乘法。

    类似乘法的 LOD 取位：找 rest 第一个 1（位置 p），t = 2^(w-1-p)×(1.t̂)；
    两次乘法的输入各自独立取位：一次项乘数 t1 取 c1_len 位、二次项乘数 t2
    取 c2_len 位；移位随 p：一次项 2^(w-1-p)，二次项 2^(2(w-1-p))
    （一次项和二次项影响不同）。
    """
    w = len(rest_bits)
    p = rest_bits.find('1')
    if p < 0:
        return row.c0
    shift = w - 1 - p                       # t = 2^shift × (1.t̂)
    tail = rest_bits[p + 1:]
    t1 = _one_point(tail, c1_len)
    t2 = _one_point(tail, c2_len)
    linear_c = row.c1_int * (2.0 ** -row.scale1)                  # C1
    quad_c = row.c2_int * (2.0 ** -row.scale2) * (2.0 ** shift)   # C2·2^s
    inner = linear_c + quad_c * t2           # 乘法 1：C2×t2（+ C1）
    return row.c0 + ((2.0 ** shift) * t1) * inner   # 乘法 2：t1×inner（+ C0）


def encode_exp_coeff(delta: float, rows, d1: int, d2: int, c1_len: int, c2_len: int) -> float:
    """2 元素模式：系数表 + LOD 取位，返回 FP16 的 2^delta 近似。"""
    z = float(np.float16(max(delta, EXP_MIN)))
    n = int(np.floor(z))
    frac = z - n
    f_bits = int(floor(frac * 1024 + 0.5))   # 小数位四舍五入（half-up）
    if f_bits == 1024:                        # 舍入进位到指数位（frac → 1）
        f_bits = 0
        n += 1
    seg = f_bits >> (10 - d1)
    rest_bits = f"{f_bits & ((1 << (10 - d1)) - 1):0{10 - d1}b}"
    value = eval_coeff_poly(rows[seg], rest_bits, c1_len, c2_len)
    carry = 0
    if value >= 2.0:                        # 进位到指数位
        value *= 0.5
        carry = 1
    n += carry
    if n < FP16_MIN_NORMAL_EXP:
        return 0.0
    field = int(floor((value - 1.0) * 1024 + 0.5))   # 小数末位四舍五入
    if field == 1024:                                # 舍入进位到指数位
        field = 0
        n += 1
    field = max(0, field)
    packed = ((n + 15) << 10) | field
    return f16_from_bits(packed & 0xFFFF)
