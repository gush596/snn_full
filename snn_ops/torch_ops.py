"""torch 向量化算子：与 snn_ops 标量路径逐位一致的批量实现。

- mul_mapping / mul_map_value / mul_value / shift_add_value：乘法 D 列表的
  T2D3 映射（build_lut 同一张表），向量化 map_value / shift_add_value。
- exp_value / div_value / sqrt_value：按 ApproxConfig / SqrtConfig 自动选
  1 元素（查表+进位）或 2 元素（系数表+LOD）模式，与 exp.py / reciprocal.py /
  sqrt.py 的标量语义逐位一致（float64 计算，同一运算次序）。

所有函数接受 torch.Tensor（任意形状，浮点），返回 torch.Tensor。
d_list 参数必须传 tuple（lru_cache 需要可哈希）。
"""

from functools import lru_cache

import numpy as np
import torch

from .config import ApproxConfig, SqrtConfig
from .exp import EXP_MIN, FP16_MIN_NORMAL_EXP, lut_table as _exp_lut
from .multiply import build_lut
from .reciprocal import _lut_table as _recip_lut
from .sqrt import SQRT2_FP16, _lut_table as _sqrt_lut
from .tables import division_rows, exp_rows, sqrt_rows


def _ldexp(mantissa: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    return torch.ldexp(mantissa, exponent.to(torch.int64))


def _f16_round_half_up(x: torch.Tensor) -> torch.Tensor:
    """舍入到 FP16：小数末位四舍五入（half-up）+ 进位传播 + 范围饱和（对应
    bitutils.f16_round_half_up；超上限 → ±65504，次正规域 2^-24 网格；假设输入有限）。"""
    sign = torch.where(x < 0, -torch.ones_like(x), torch.ones_like(x))
    v = x.abs()
    frac, e = torch.frexp(v)
    r = torch.floor(frac * 2048.0 + 0.5)            # 11 位有效，四舍五入
    carry = (r == 2048).to(torch.int64)             # 进位到指数
    r = torch.where(carry == 1, torch.full_like(r, 1024.0), r)
    normal = _ldexp(r / 2048.0, e + carry)
    sub = torch.floor(v * 2.0 ** 24 + 0.5) * 2.0 ** -24   # 次正规域 2^-24 网格
    out = torch.where(v < 2.0 ** -14, sub, normal)
    return sign * out.clamp(max=65504.0)            # 上限饱和


# ---------------------------------------------------------------------------
# 乘法：T2D3 映射（向量化 map_value / mul_value / shift_add_value）
# ---------------------------------------------------------------------------

@lru_cache(maxsize=32)
def mul_mapping(d_list, use_round: bool, device: str = "cpu") -> torch.Tensor:
    """build_lut 的 torch 版：FP16 尾数 1024 项 → 映射位域增量（int32）。"""
    mant, exp_off = build_lut(list(d_list), use_round)
    combined = mant.astype(np.int32) + (exp_off.astype(np.int32) << 10)
    return torch.as_tensor(combined, dtype=torch.int32, device=device)


def _mapped_bits(operand: torch.Tensor, mapping: torch.Tensor):
    """map_value 的位级中间量：(negative, magnitude)。

    先转 FP16 再 clamp（与先 clamp 再转 FP16 逐位等价：FP16 转换只会
    舍入到 ≤65504 或 inf，inf 被 clamp 饱和到 65504；对标量
    multiply.map_value 的先 clamp 语义一致），可直接接受 bf16 等原生 dtype。
    """
    bits = operand.to(torch.float16).clamp(-65504.0, 65504.0).contiguous().view(torch.int16).to(torch.int32)
    exponent = bits & 0x7C00
    frac = (bits & 0x3FF).to(torch.long)
    magnitude = torch.where(exponent == 0, torch.zeros_like(exponent), exponent + mapping[frac])
    return bits < 0, magnitude.clamp(max=0x7BFF)


def mul_map_value(operand: torch.Tensor, mapping: torch.Tensor,
                  dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """T2D(operand)：查 LUT 把 FP16 操作数映射为编码解码值（向量化 map_value）。"""
    negative, magnitude = _mapped_bits(operand, mapping)
    out = magnitude.to(torch.int16).view(torch.float16).to(dtype)
    return torch.where(negative, -out, out)


def mul_value(operand: torch.Tensor, multiplier: torch.Tensor, mapping: torch.Tensor,
              dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """multiplier × T2D(operand)（向量化 multiply.mul_value）。"""
    return mul_map_value(operand, mapping, dtype) * multiplier


@lru_cache(maxsize=32)
def shift_codes(d_list, use_round: bool, device: str = "cpu") -> torch.Tensor:
    """尾数码值 → 移位加法有符号项（正码 k+1 表示第 k 位；0 补位）。"""
    mant, _ = build_lut(list(d_list), use_round)
    codes = np.zeros((1024, 11), dtype=np.int32)   # 1024+m 最多 11 个置位
    for m in set(mant.tolist()) - {1023}:
        positions = [bit + 1 for bit in range(10, -1, -1) if (1024 + m) & (1 << bit)]
        codes[m, :len(positions)] = positions
    codes[1023, :2] = (12, -1)          # 饱和尾数 2-2^-10：两个带符号移位项
    return torch.as_tensor(codes, dtype=torch.int32, device=device)


def shift_add_value(operand: torch.Tensor, multiplier: torch.Tensor, mapping: torch.Tensor,
                    codes: torch.Tensor) -> torch.Tensor:
    """multiplier × T2D(operand) 的移位加法模拟（向量化 multiply.shift_add_value）。"""
    negative, magnitude = _mapped_bits(operand, mapping)
    mant = (magnitude & 1023).to(torch.long)
    exp_field = (magnitude >> 10).unsqueeze(-1) - 15
    c = codes[mant]
    shifts = exp_field + c.abs() - 11
    values, shifts = torch.broadcast_tensors(multiplier.to(torch.float64).unsqueeze(-1), shifts)
    terms = _ldexp(values, shifts)
    terms = terms.masked_fill((c == 0) | (magnitude == 0).unsqueeze(-1), 0.0)
    total = torch.where(c < 0, -terms, terms).sum(dim=-1)
    return torch.where(negative, -total, total)


# ---------------------------------------------------------------------------
# 系数表 → 张量（C0/c1/c2 + 移位比例）
# ---------------------------------------------------------------------------

def _rows_to_tensors(rows, device):
    c0 = torch.tensor([r.c0 for r in rows], dtype=torch.float64, device=device)
    c1 = torch.tensor([float(r.c1_int) for r in rows], dtype=torch.float64, device=device)
    c2 = torch.tensor([float(r.c2_int) for r in rows], dtype=torch.float64, device=device)
    inv_s1 = torch.tensor([2.0 ** -r.scale1 for r in rows], dtype=torch.float64, device=device)
    inv_s2 = torch.tensor([2.0 ** -r.scale2 for r in rows], dtype=torch.float64, device=device)
    return c0, c1, c2, inv_s1, inv_s2


# ---------------------------------------------------------------------------
# eval_coeff_poly 的向量化原语：按 rest 位串查 (shift, t1, t2)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=32)
def _rest_tables(width: int, c1_len: int, c2_len: int, device: str = "cpu"):
    """rest（w 位，0..2^w-1）→ (shift, t1, t2, valid)；rest==0 时 valid=False。"""
    n = 1 << width
    shift_arr = np.zeros(n, dtype=np.float64)
    t1_arr = np.ones(n, dtype=np.float64)
    t2_arr = np.ones(n, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    for rest in range(1, n):
        bits = f"{rest:0{width}b}"
        p = bits.find('1')
        shift = width - 1 - p
        tail = bits[p + 1:]

        def one_point(b, w_len):
            keep = b[:w_len].ljust(w_len, '0')
            return 1.0 + int(keep, 2) / (1 << w_len)

        shift_arr[rest] = shift
        t1_arr[rest] = one_point(tail, c1_len)
        t2_arr[rest] = one_point(tail, c2_len)
        valid[rest] = True
    mk = lambda a: torch.as_tensor(a, device=device)   # noqa: E731
    return mk(shift_arr), mk(t1_arr), mk(t2_arr), mk(valid)


def _eval_coeff_poly(rows, seg: torch.Tensor, rest: torch.Tensor, width: int,
                     c1_len: int, c2_len: int) -> torch.Tensor:
    """P = C0 + t1·(C1 + C2·t2) 的向量化（Horner 两次乘法，运算次序与
    exp.eval_coeff_poly 一致）。"""
    device = rest.device
    c0, c1, c2, inv_s1, inv_s2 = rows
    shift, t1, t2, valid = _rest_tables(width, c1_len, c2_len, str(device))
    s = seg.to(torch.long)
    idx = rest.to(torch.long)
    sh = shift[idx]
    pow2_s = _ldexp(torch.ones_like(sh), sh)
    linear_c = c1[s] * inv_s1[s]
    quad_c = (c2[s] * inv_s2[s]) * pow2_s
    inner = linear_c + quad_c * t2[idx]              # 乘法 1：C2×t2
    value = c0[s] + (pow2_s * t1[idx]) * inner       # 乘法 2：t1×inner
    return torch.where(valid[idx], value, c0[s])


# ---------------------------------------------------------------------------
# 指数：1 元素查表+进位 / 2 元素系数表+LOD
# ---------------------------------------------------------------------------

def _exp_split(delta: torch.Tensor):
    """FP16 截断 + 拆分 n = floor(z)、frac = z - n（与标量一致）。"""
    z = delta.clamp(min=EXP_MIN).to(torch.float16).to(torch.float64)
    n = torch.floor(z)
    return n, z - n


def _exp_address(frac: torch.Tensor, d1: int, style: str):
    """fraction → (地址, 进位)，向量化 exp.exp_address。"""
    bins_count = 1 << d1
    if style == "v2":
        bins = torch.floor(frac * bins_count + 0.5).to(torch.int64)
        return bins & (bins_count - 1), bins >> d1
    if style == "v1":
        bits = (1.0 + frac).to(torch.float16).contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
        carry = (bits == 0x4000).to(torch.int64)
        addr = (bits >> (10 - d1)) & (bins_count - 1)
        return torch.where(carry == 1, torch.zeros_like(addr), addr), carry
    raise ValueError(f"未知地址风格 {style!r}")


def _pack_exp(value: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """(≈2^frac, 指数 n) → FP16 的 2^(n+frac)（带下溢与进位语义）。"""
    carry = (value >= 2.0).to(torch.float64)
    value = torch.where(carry == 1, value * 0.5, value)
    n = n + carry
    underflow = n < FP16_MIN_NORMAL_EXP
    field = torch.floor((value - 1.0) * 1024 + 0.5).to(torch.int64)   # 小数末位四舍五入
    rcarry = (field == 1024).to(torch.int64)     # 舍入进位到指数位
    field = torch.where(field >= 1024, torch.zeros_like(field), field).clamp(min=0)
    n = n + rcarry
    packed = ((n.to(torch.int64) + 15) << 10) | field
    out = torch.where(underflow, torch.zeros_like(packed), packed)
    return out.to(torch.int16).view(torch.float16).to(torch.float64)


def exp_value(delta: torch.Tensor, cfg: ApproxConfig, style: str = "v2") -> torch.Tensor:
    """指数向量化调度：1 元素查表+进位 / 2 元素系数表+LOD（对应 exp.py）。"""
    device = delta.device
    if cfg.mode == "lut":
        n, frac = _exp_split(delta)
        d1 = cfg.d_list[0]
        addr, carry = _exp_address(frac, d1, style)
        n = n + carry
        table = torch.as_tensor(_exp_lut(d1), dtype=torch.int64, device=device)
        packed = ((n.to(torch.int64) + 15) << 10) | table[addr]
        out = torch.where(n >= FP16_MIN_NORMAL_EXP, packed, torch.zeros_like(packed))
        return out.to(torch.int16).view(torch.float16).to(torch.float64)
    n, frac = _exp_split(delta)
    d1, d2 = cfg.d_list
    w = 10 - d1
    fb = torch.floor(frac * 1024 + 0.5).to(torch.int64)   # 小数位四舍五入（half-up）
    icarry = (fb == 1024).to(torch.float64)               # 舍入进位到指数位
    f_bits = fb & 0x3FF
    n = n + icarry
    seg = f_bits >> w
    rest = f_bits & ((1 << w) - 1)
    rows = _rows_to_tensors(exp_rows(d1, d2, cfg.c1_len, cfg.c2_len, cfg.objective), str(device))
    value = _eval_coeff_poly(rows, seg, rest, w, cfg.c1_len, cfg.c2_len)
    return _pack_exp(value, n)


# ---------------------------------------------------------------------------
# 除法（倒数）：1 元素查表+进位 / 2 元素系数表+LOD
# ---------------------------------------------------------------------------

def div_value(x: torch.Tensor, cfg: ApproxConfig, style: str = "v2") -> torch.Tensor:
    """1/x 的向量化调度（对应 reciprocal.py；x > 0）。"""
    device = x.device
    frac, e = torch.frexp(x)
    m = frac + frac
    if cfg.mode == "lut":
        d1 = cfg.d_list[0]
        addr, carry = _exp_address(m - 1.0, d1, style)
        table = torch.as_tensor(_recip_lut(d1), dtype=torch.int64, device=device)
        two_over = ((15 << 10) | table[addr]).to(torch.int16).view(torch.float16).to(torch.float64)
        out = _ldexp(two_over, -e)
        half_scale = _ldexp(torch.ones_like(out), -e)          # m 舍入到 2 → 1/m = 0.5
        one_scale = _ldexp(torch.ones_like(out), 1 - e)        # 表值 2.0 → 1/m = 1.0
        out = torch.where(addr == 0, one_scale, out)
        return _f16_round_half_up(torch.where(carry == 1, half_scale, out))  # 进位优先
    m_bits = m.to(torch.float16).contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    d1, d2 = cfg.d_list
    w = 10 - d1
    f_bits = m_bits & 0x3FF
    seg = f_bits >> w
    rest = f_bits & ((1 << w) - 1)
    rows = _rows_to_tensors(division_rows(d1, d2, cfg.c1_len, cfg.c2_len, cfg.objective), str(device))
    value = _eval_coeff_poly(rows, seg, rest, w, cfg.c1_len, cfg.c2_len)
    out = _ldexp(value, 1 - e)
    half_scale = _ldexp(torch.ones_like(out), -e)              # FP16 尾数舍入到 2
    return _f16_round_half_up(torch.where(m_bits == 0x4000, half_scale, out))


# ---------------------------------------------------------------------------
# 根号：1 元素查表+进位 / 2 元素系数表+LOD（两种缩放选择）
# ---------------------------------------------------------------------------

def _normalize4(x: torch.Tensor):
    """x → (y_bits, k)：y = FP16(x·4^-k) ∈ [1,4) 的位模式（对应 sqrt._normalize4）。"""
    frac, e = torch.frexp(x)
    ei = e.to(torch.int64)
    k = torch.div(ei - 1, 2, rounding_mode='floor')
    y = frac * _ldexp(torch.ones_like(frac), ei - 2 * k)
    y_bits = y.to(torch.float16).contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    e_field = (y_bits >> 10) & 0x1F
    carry = e_field == 17                      # FP16 舍入到 4.0 → 归一化进位
    y_bits = torch.where(carry, torch.full_like(y_bits, 0x3C00), y_bits)
    return y_bits, k + carry.to(torch.int64)


def sqrt_value(x: torch.Tensor, cfg: SqrtConfig, style: str = "v2") -> torch.Tensor:
    """√x 的向量化调度（对应 sqrt.py；x > 0）。"""
    device = x.device
    y_bits, k = _normalize4(x)
    e_field = (y_bits >> 10) & 0x1F
    mant = y_bits & 0x3FF
    d1 = cfg.d_list[0]
    if cfg.mode == "lut":
        if cfg.scale_mode == "x2":
            z = ((15 << 10) | mant).to(torch.int16).view(torch.float16).to(torch.float64)
            addr, carry = _exp_address(z - 1.0, d1, style)
            table = torch.as_tensor(_sqrt_lut(d1, d1), dtype=torch.int64, device=device)
            grid = ((15 << 10) | table[addr]).to(torch.int16).view(torch.float16).to(torch.float64)
            carried = torch.full_like(grid, 1.0 + round((np.sqrt(2.0) - 1.0) * 32.0) / 32.0)
            value = torch.where(carry == 1, carried, grid)
            upper = (e_field == 16).to(torch.float64)
            value = value * torch.where(upper == 1, torch.full_like(value, SQRT2_FP16),
                                        torch.ones_like(value))
        else:                                   # "x4"
            half = d1 - 1
            e0 = e_field & 1
            j = mant >> (10 - half)
            p = 1 - e0
            base = _ldexp(1.0 + j.to(torch.float64) / (1 << half), p)
            value = 1.0 + torch.round((torch.sqrt(base) - 1.0) * 32.0) / 32.0
    else:
        d2 = cfg.d_list[1]
        if cfg.scale_mode == "x2":
            w = 10 - d1
            seg = mant >> w
            rest = mant & ((1 << w) - 1)
            rows = _rows_to_tensors(sqrt_rows(d1, d2, cfg.c1_len, cfg.c2_len, "x2", cfg.objective), str(device))
            value = _eval_coeff_poly(rows, seg, rest, w, cfg.c1_len, cfg.c2_len)
            upper = (e_field == 16).to(torch.float64)
            value = value * torch.where(upper == 1, torch.full_like(value, SQRT2_FP16),
                                        torch.ones_like(value))
        else:                                   # "x4"
            half = d1 - 1
            e0 = e_field & 1
            j = mant >> (10 - half)
            address = (e0 << half) | j
            w = 10 - half
            rest = mant & ((1 << w) - 1)
            rows = _rows_to_tensors(sqrt_rows(d1, d2, cfg.c1_len, cfg.c2_len, "x4", cfg.objective), str(device))
            value = _eval_coeff_poly(rows, address, rest, w, cfg.c1_len, cfg.c2_len)
    return _f16_round_half_up(_ldexp(value, k))
