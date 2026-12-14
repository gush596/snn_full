"""GPU 映射（查表）版算子：类比 mm4 `gush_core` 的 `maping_gpu` 快速路径。

mm4 的 GPU 映射思想（`neuron_map.py::maping_gpu` / `softmax/gpu_softmax.py`）：
把所有依赖"小数/尾数"的计算**离线预计算进查找表**，设备端只做
**位抽取（>>15 / >>10 / &0x3FF）+ 表 gather + 位拼装 + .view(float16)**，
无逐元素循环、无 exp/除法/多项式——全程 GPU 张量指令。

本模块把 snn_full 的四个算子按同一思想实现：
- **乘法（T2D3 映射）**：沿用 mm3 的同构性——1024 项尾数表（mant + 指数增量），
  运行时 gather 后与指数域相加、符号拼装（`maping_gpu` 同款位技巧）。
- **指数 / 除法 / 根号**：输出（FP16 精度）是**输入 FP16 位模式**的纯函数
  （÷/√ 可能超出 FP16 范围但仍是 FP16 精度的值，因此表存 **float32 值**精确承载），
  65536 项全映射表：`out = table[bits(x)]`，一次 gather 完成。
  表由 `torch_ops` 参考实现逐项生成 ⇒ 构建即保证与标量 / torch 路径**逐位一致**
  （tests/test_gpu_map.py 有全量位模式回归）。
  表大小：65536 × 4B = 256KB / 算子 / 配置，GPU L2 常驻量级。

所有函数接受任意 dtype 的 torch.Tensor（CPU/CUDA 均可，随输入设备），
输出 torch.float32（FP16 精度语义，与参考实现逐位一致；乘法输出同）；
转 float64 即可与 torch_ops 的 float64 输出逐值对比。

CUDA / CPU 语义完全相同（纯整数 gather），有 CUDA 时自动在 GPU 执行。
"""

from functools import lru_cache

import numpy as np
import torch

from .config import ApproxConfig, MulConfig, SqrtConfig
from .torch_ops import div_value as _div_ref
from .torch_ops import exp_value as _exp_ref
from .torch_ops import mul_map_value as _mul_ref
from .torch_ops import sqrt_value as _sqrt_ref

_FP16_PATTERNS = 1 << 16


def _cfg_key(cfg) -> tuple:
    """配置 → 可缓存的键（mode 由 D 列表长度推导，不入键）。"""
    if isinstance(cfg, SqrtConfig):
        return ("sqrt", tuple(cfg.d_list), cfg.c1_len, cfg.c2_len, cfg.scale_mode)
    if isinstance(cfg, ApproxConfig):
        return ("approx", tuple(cfg.d_list), cfg.c1_len, cfg.c2_len)
    raise TypeError(f"不支持的配置类型 {type(cfg)}")


# ---------------------------------------------------------------------------
# 指数 / 除法 / 根号：输入 FP16 位模式 → 输出 FP16 位模式 全映射表
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _full_map_table(kind: str, key: tuple, device: str) -> torch.Tensor:
    """对全部 2^16 个 FP16 位模式求参考实现输出，存为 float32 值表。

    参考输出是 FP16 精度值（含超 FP16 范围的溢出值，如 1/x 的 2^18 量级），
    float32 可无损承载（24 位尾数 ≥ FP16 的 11 位）。
    """
    patterns = (torch.arange(_FP16_PATTERNS, dtype=torch.int32, device="cpu")
                .to(torch.int16).view(torch.float16).to(torch.float64))
    d_list, c1_len, c2_len = key[1], key[2], key[3]
    if kind == "exp":
        cfg = ApproxConfig(d_list, c1_len, c2_len)
        out = _exp_ref(patterns, cfg)
    elif kind == "div":
        cfg = ApproxConfig(d_list, c1_len, c2_len)
        out = _div_ref(patterns, cfg)
    elif kind == "sqrt":
        cfg = SqrtConfig(d_list, c1_len, c2_len, key[4])
        out = _sqrt_ref(patterns, cfg)
    else:
        raise ValueError(kind)
    return out.to(torch.float32).to(device)


def _gather(bits: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    return table[bits.to(torch.long) & 0xFFFF]


def exp_map_value(delta: torch.Tensor, cfg: ApproxConfig) -> torch.Tensor:
    """2^δ 的 GPU 映射版（对应 torch_ops.exp_value，逐值一致）。"""
    from .exp import EXP_MIN
    z = delta.clamp(min=EXP_MIN).to(torch.float16)   # 与参考一致：clamp 后 FP16 截断
    bits = z.contiguous().view(torch.int16).to(torch.int32)
    table = _full_map_table("exp", _cfg_key(cfg), str(delta.device))
    return _gather(bits, table)


def div_map_value(x: torch.Tensor, cfg: ApproxConfig) -> torch.Tensor:
    """1/x 的 GPU 映射版（对应 torch_ops.div_value，逐值一致）。"""
    bits = x.to(torch.float16).contiguous().view(torch.int16).to(torch.int32)
    table = _full_map_table("div", _cfg_key(cfg), str(x.device))
    return _gather(bits, table)


def sqrt_map_value(x: torch.Tensor, cfg: SqrtConfig) -> torch.Tensor:
    """√x 的 GPU 映射版（对应 torch_ops.sqrt_value，逐值一致）。"""
    bits = x.to(torch.float16).contiguous().view(torch.int16).to(torch.int32)
    table = _full_map_table("sqrt", _cfg_key(cfg), str(x.device))
    return _gather(bits, table)


# ---------------------------------------------------------------------------
# 乘法：T2D3 1024 项同构性映射表（maping_gpu 同款位技巧）
# ---------------------------------------------------------------------------

@lru_cache(maxsize=32)
def mul_map_table(d_list: tuple, use_round: bool, device: str) -> torch.Tensor:
    """build_lut 的设备表：frac → (mant + exp_off<<10) 的 int32 增量。"""
    from .multiply import build_lut
    mant, exp_off = build_lut(list(d_list), use_round)
    combined = mant.astype(np.int32) + (exp_off.astype(np.int32) << 10)
    return torch.as_tensor(combined, dtype=torch.int32, device=device)


def mul_map_value(operand: torch.Tensor, mapping: torch.Tensor) -> torch.Tensor:
    """T2D(operand) 的 GPU 映射版（maping_gpu：拆位 → gather → 拼装）。

    语义与 torch_ops.mul_map_value 一致：次正规冲刷 0（含指数增量）、溢出饱和 0x7BFF。
    输出 float32（值为 FP16 位模式的无损重解释）。
    """
    bits = operand.clamp(-65504.0, 65504.0).to(torch.float16).contiguous()
    raw = bits.view(torch.int16).to(torch.int32)
    signs = (raw >> 15) & 0x1                      # maping_gpu：signs / exponents / fractions
    exponents = (raw >> 10) & 0x1F
    fractions = (raw & 0x3FF).to(torch.long)
    result_m = mapping[fractions]                  # gather（fractions_out/index_2 合并表）
    magnitude = (exponents << 10) + result_m
    magnitude = torch.where(exponents == 0, torch.zeros_like(magnitude), magnitude)  # 次正规 → 0
    magnitude = magnitude.clamp(max=0x7BFF)        # 溢出饱和（与 torch_ops 一致）
    out_bits = (signs << 15) | magnitude
    return out_bits.to(torch.int16).view(torch.float16).to(torch.float32)
