"""GPU 映射（查表）版算子：类比 mm4 `gush_core` 的 `maping_gpu` 快速路径。

mm4 的 GPU 映射思想（`neuron_map.py::maping_gpu` / `softmax/gpu_softmax.py`）：
把所有依赖"小数/尾数"的计算**离线预计算进查找表**，设备端只做
**位抽取（>>15 / >>10 / &0x3FF）+ 表 gather + 位拼装 + .view(float16)**，
无逐元素循环、无 exp/除法/多项式——全程 GPU 张量指令。

本模块把 snn_full 的四个算子按同一思想实现：
- **乘法（T2D3 映射）**：沿用 mm3 的同构性——1024 项尾数表（mant + 指数增量），
  运行时 gather 后与指数域相加、符号拼装（`maping_gpu` 同款位技巧）。
- **指数 / 除法 / 根号**：输出（FP16）是**输入 FP16 位模式**的纯函数，
  65536 项全映射表（存 **FP16 位模式 uint16**，输出饱和后恒在 FP16 范围内）：
  `out = table[bits(x)]`，一次 gather 完成。
  表由 `torch_ops` 参考实现逐项生成 ⇒ 构建即保证与标量 / torch 路径**逐位一致**
  （tests/test_gpu_map.py 有全量位模式回归）。
  表**落盘缓存**于 `snn_ops/gpu_tables/`（.npy，每算子/配置 128KB）：每次运行先查表，
  有则直接 load，无则建表并保存（lru_cache 再做进程内缓存）。
  表大小：65536 × 2B = 128KB / 算子 / 配置，GPU L2 常驻量级。

所有函数接受任意 dtype 的 torch.Tensor（CPU/CUDA 均可，随输入设备），
输出 torch.float32（FP16 精度语义，与参考实现逐位一致；乘法输出同）；
转 float64 即可与 torch_ops 的 float64 输出逐值对比。

CUDA / CPU 语义完全相同（纯整数 gather），有 CUDA 时自动在 GPU 执行。
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .config import ApproxConfig, MulConfig, SqrtConfig
from .torch_ops import div_value as _div_ref
from .torch_ops import exp_value as _exp_ref
from .torch_ops import mul_map_value as _mul_ref
from .torch_ops import sqrt_value as _sqrt_ref

_FP16_PATTERNS = 1 << 16
_TABLE_DIR = Path(__file__).resolve().parent / "gpu_tables"
_TABLE_VER = "v2"          # 表语义版本：算子实现变更时递增，旧表自动失效


def set_table_dir(path) -> Path:
    """指定映射表落盘目录（默认 snn_ops/gpu_tables/）。"""
    global _TABLE_DIR
    _TABLE_DIR = Path(path)
    _full_map_table.cache_clear()
    return _TABLE_DIR


def _cfg_key(cfg) -> tuple:
    """配置 → 可缓存的键（mode 由 D 列表长度推导，不入键；objective 末位）。"""
    if isinstance(cfg, SqrtConfig):
        return ("sqrt", tuple(cfg.d_list), cfg.c1_len, cfg.c2_len, cfg.scale_mode, cfg.objective)
    if isinstance(cfg, ApproxConfig):
        return ("approx", tuple(cfg.d_list), cfg.c1_len, cfg.c2_len, cfg.objective)
    raise TypeError(f"不支持的配置类型 {type(cfg)}")


# ---------------------------------------------------------------------------
# 指数 / 除法 / 根号：输入 FP16 位模式 → 输出 FP16 位模式 全映射表
# ---------------------------------------------------------------------------

def _table_path(kind: str, key: tuple) -> Path:
    """配置键 → 表文件路径（每个算子/配置/目标函数一张表）。"""
    d_list, c1, c2 = key[1], key[2], key[3]
    name = f"{kind}_{_TABLE_VER}_d{'-'.join(map(str, d_list))}_c1-{c1}_c2-{c2}"
    if kind == "sqrt":
        name += f"_{key[4]}"
    if key[-1] != "max":
        name += f"_obj-{key[-1]}"
    return _TABLE_DIR / f"{name}.npy"


@lru_cache(maxsize=64)
def _full_map_table(kind: str, key: tuple, device: str) -> torch.Tensor:
    """对全部 2^16 个 FP16 位模式求参考实现输出，存为 FP16 位模式表（uint16）。

    输出经 FP16 舍入+饱和后恒为 FP16 可表示数，表直接存位模式。
    **每次运行检查有没有表**：有则 load，无则由 torch_ops 参考生成并保存。
    """
    path = _table_path(kind, key)
    if path.exists():                                   # 有表 → 直接 load
        patt = torch.from_numpy(np.load(path).astype(np.uint16))
    else:                                               # 无表 → 建表并保存
        patterns = (torch.arange(_FP16_PATTERNS, dtype=torch.int32, device="cpu")
                    .to(torch.int16).view(torch.float16).to(torch.float64))
        d_list, c1_len, c2_len = key[1], key[2], key[3]
        objective = key[-1]
        if kind == "exp":
            out = _exp_ref(patterns, ApproxConfig(d_list, c1_len, c2_len, objective=objective))
        elif kind == "div":
            out = _div_ref(patterns, ApproxConfig(d_list, c1_len, c2_len, objective=objective))
        elif kind == "sqrt":
            out = _sqrt_ref(patterns, SqrtConfig(d_list, c1_len, c2_len, key[4], objective=objective))
        else:
            raise ValueError(kind)
        values = out.to(torch.float32).cpu()
        patt = values.to(torch.float16).contiguous().view(torch.int16).to(torch.uint16)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, patt.numpy())
    out = patt.to(torch.int16).view(torch.float16).to(torch.float32)
    return out.to(device)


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
    bits = operand.to(torch.float16).clamp(-65504.0, 65504.0).contiguous()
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
