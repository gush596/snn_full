"""FP16 位级工具：位串互转、二进制串加减、LOD（找第一个 1）、FP16 舍入。

沿用 mm4/softmax/mm3_multiply.py 的字符串位操作语义，抽成公共工具供
乘法、指数、除法、根号共用（融合的核心：所有算子共享同一套位操作原语）。
"""

import math

import numpy as np


def f16_to_bits(value) -> int:
    """Python float / np.float16 -> FP16 位模式（uint16 整数）。"""
    with np.errstate(over='ignore'):
        f16 = value if isinstance(value, np.float16) else np.float16(value)
        return int(np.array([f16]).view(np.uint16)[0])


def f16_from_bits(bits: int) -> float:
    """FP16 位模式 -> Python float。"""
    return float(np.array([np.uint16(bits)], dtype=np.uint16).view(np.float16)[0])


def f16_bin(value) -> str:
    """FP16 值 -> 16 字符位串 'seeeeeeemmmmmmmm'。"""
    return f"{f16_to_bits(value):016b}"


def bin_to_f16(bin_str: str) -> float:
    return f16_from_bits(int(bin_str, 2))


def str_add_str(bin_str: str, add_num) -> str:
    """二进制串 + 整数（或二进制串），按原长度截断（模加，与 mm4 一致）。"""
    add_num = int(add_num, 2) if isinstance(add_num, str) else int(add_num)
    num = int(bin_str, 2) + add_num
    length = len(bin_str)
    s = bin(num)[2:]
    return ('0' * (length - len(s)) + s)[-length:] if len(s) < length else s[-length:]


def str_sub_str(bin_str: str, sub_num) -> str:
    """二进制串 - 整数（或二进制串），下溢置全 0（与 mm4 一致）。"""
    sub_num = int(sub_num, 2) if isinstance(sub_num, str) else int(sub_num)
    num0 = int(bin_str, 2)
    if num0 < sub_num:
        return '0' * len(bin_str)
    num = num0 - sub_num
    length = len(bin_str)
    s = bin(num)[2:]
    return ('0' * (length - len(s)) + s)[-length:] if len(s) < length else s[-length:]


def find_first_one(bin_str: str) -> int:
    """LOD：找第一个 '1' 的位置（0 起，自左向右）。

    与乘法 `_find_first_one` 语义一致：不检查最后一位（孤立的末位 1
    不构成有效脉冲周期）。找不到返回 -1。
    """
    for i, bit in enumerate(bin_str[:-1]):
        if bit == '1':
            return i
    return -1


def f16_round_half_up(value: float) -> float:
    """舍入到 FP16：小数末位四舍五入（half-up）+ 进位传播 + 范围饱和。

    保留 1+10 位有效位，第 12 位半进位（四舍五入）；舍入跨 2 的幂边界时
    指数 +1（进位，如 2-2^-12 → 2.0）。**不产生超 FP16 范围的结果**：
    超上限（含舍入后溢出）→ ±65504（饱和）；次正规域按 2^-24 网格
    四舍五入（可进位到最小正则数）。返回值恒为 FP16 可表示数。
    """
    if value == 0.0 or not math.isfinite(value):
        return value
    sign = -1.0 if value < 0 else 1.0
    v = abs(value)
    if v < 2.0 ** -14:                     # 次正规域：FP16 网格 2^-24
        return sign * math.floor(v * 2.0 ** 24 + 0.5) * 2.0 ** -24
    frac, e = math.frexp(v)                # |value| = frac·2^e, frac ∈ [0.5, 1)
    r = math.floor(frac * 2048.0 + 0.5)    # 11 位有效，四舍五入
    if r == 2048:                          # 进位到指数
        r = 1024
        e += 1
    out = math.ldexp(r / 2048.0, e)
    return sign * min(out, 65504.0)        # 上限饱和（不产生 inf/越界值）
