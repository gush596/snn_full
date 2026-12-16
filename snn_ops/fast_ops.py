"""表驱动快速算子：与 torch_ops 逐位一致的查表实现（层路径性能优化）。

动机：torch_ops 的 exp/div/sqrt 每次调用是一长串 float64 逐元素链
（frexp/ldexp/floor/where/舍入 ~30+ 个核、多个整张量临时量），
在模型层替换（softmax/rmsnorm/silu）中对大张量逐层调用，速度慢且显存峰值高。

本模块把重链**离线折叠进查找表**，运行时只做少量位抽取 + 1 次 gather：

- **exp**：输出是输入 clamp→FP16 截断后的纯函数 ⇒ 65536 项全映射表
  （复用 gpu_map 的建表/落盘缓存，style="v2"；其余 style 回退 torch_ops 链）。
- **div（系数模式）**：输出 = f16_round(ldexp(P, 1-e))，
  P 仅依赖 m_bits 低 10 位、特殊行 m_bits==0x4000 ⇒ (key, frexp 指数 e) 二维表。
- **div（查表模式）**：输出仅依赖 (addr, carry, e) ⇒ 二维表（key = addr + 2^d1·carry）。
- **sqrt（全部模式）**：输出 = f16_round(ldexp(P, k))，P 仅依赖 _normalize4 返回的
  y_bits（符号位不影响取值）⇒ (y_bits&0x7FFF, k) 二维表。

表值全部由 **torch_ops 参考实现**在构造输入上逐项生成（构造输入精确命中
目标 (key, scale) 二元组），因此与 torch_ops（乃至标量参考）**逐位一致**：
相同 (key, scale) ⇒ 相同输出，与输入浮点值的其余低位无关（参考实现本身
即只读取这些位）。tests/test_fast_ops.py 对全量 65536 个 FP16 位模式 +
随机/极端 float64 输入逐位回归。

表落盘缓存于 `snn_ops/gpu_tables/`（int16 位模式 .npy，与 gpu_map 同目录，
文件名前缀带版本号），进程内 lru_cache 再缓存设备张量。
所有函数输出 dtype 可选（默认 float64，与 torch_ops 一致；层路径可传
float16/float32 紧凑存储——输出值恒为 FP16 可表示数，转换无损）。
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .config import ApproxConfig, SqrtConfig
from .exp import EXP_MIN
from .torch_ops import _exp_address as _exp_address_ref
from .torch_ops import _normalize4
from .torch_ops import div_value as _div_ref
from .torch_ops import exp_value as _exp_ref
from .torch_ops import mul_map_value as _mul_map_ref
from .torch_ops import sqrt_value as _sqrt_ref
from .torch_ops import mul_mapping, shift_add_value, shift_codes  # noqa: F401  参考实现复用

_TABLE_DIR = Path(__file__).resolve().parent / "gpu_tables"
_TABLE_VER = "fast-v2"       # 表语义版本：实现变更时递增，旧表自动失效

# (key, scale) 二维表的 scale 维范围（超出即已饱和，clamp 后与真值一致）
_DIV_E_LO, _DIV_E_HI = -48, 72          # div：frexp 指数 e
_SQRT_K_LO, _SQRT_K_HI = -40, 30        # sqrt：k = floor((e-1)/2) + carry
_DIV_ROWS_COEFF = 1025                  # 1024 个 m_bits 低位 + m_bits==0x4000 特殊行
_SQRT_KEY_MAX = 1 << 15                 # y_bits 去符号位（0x7FFF）


def set_table_dir(path) -> Path:
    """指定映射表落盘目录（默认 snn_ops/gpu_tables/）。"""
    global _TABLE_DIR
    _TABLE_DIR = Path(path)
    _div_coeff_table.cache_clear()
    _div_lut_table.cache_clear()
    _sqrt_table.cache_clear()
    return _TABLE_DIR


def _cfg_key(cfg) -> tuple:
    if isinstance(cfg, SqrtConfig):
        return ("sqrt", tuple(cfg.d_list), cfg.c1_len, cfg.c2_len, cfg.scale_mode, cfg.objective)
    if isinstance(cfg, ApproxConfig):
        return ("approx", tuple(cfg.d_list), cfg.c1_len, cfg.c2_len, cfg.objective)
    raise TypeError(f"不支持的配置类型 {type(cfg)}")


def _table_path(name: str) -> Path:
    return _TABLE_DIR / f"{name}.npy"


def _load_or_build(name: str, build_fn) -> torch.Tensor:
    """落盘缓存：有表 load，无表 build 后保存（int16 位模式）。"""
    path = _table_path(name)
    if path.exists():
        return torch.from_numpy(np.load(path).astype(np.int16))
    patt = build_fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, patt.numpy())
    return patt


def _fp16_bits(values: torch.Tensor) -> torch.Tensor:
    """FP16 值张量 → int16 位模式（值已 FP16 可表示）。"""
    return values.to(torch.float32).to(torch.float16).contiguous().view(torch.int16)


def _gather_bits(table: torch.Tensor, index: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    bits = table.reshape(-1)[index]
    return bits.view(torch.float16).to(dtype)


# ---------------------------------------------------------------------------
# 指数：全映射表（复用 gpu_map 建表 + 落盘缓存；style="v2"）
# ---------------------------------------------------------------------------

def exp_value(delta: torch.Tensor, cfg: ApproxConfig, style: str = "v2",
              dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """2^δ 查表版（与 torch_ops.exp_value 逐位一致；style≠v2 回退参考链）。"""
    if style != "v2":
        return _exp_ref(delta, cfg, style).to(dtype)
    from .gpu_map import _full_map_table
    z = delta.clamp(min=EXP_MIN).to(torch.float16)
    idx = z.contiguous().view(torch.int16).to(torch.long) & 0xFFFF
    table = _full_map_table("exp", _cfg_key(cfg), str(delta.device))
    return table[idx].to(dtype)


# ---------------------------------------------------------------------------
# 除法（倒数）：(key, e) 二维表
# ---------------------------------------------------------------------------

def _div_build_inputs(key: torch.Tensor, e: torch.Tensor, cfg: ApproxConfig):
    """(key, e) → 构造 x = m·2^(e-1)，使 torch_ops.div_value 读到该 (key, e)。"""
    if cfg.mode == "lut":
        raise ValueError("lut 模式由 _div_lut_table 构建")
    m = torch.where(key < _DIV_ROWS_COEFF - 1,
                    1.0 + key.to(torch.float64) / 1024.0,      # m_bits = 0x3C00 | key
                    torch.full_like(key.to(torch.float64), 2.0 - 2.0 ** -12))  # 舍入到 0x4000
    return torch.ldexp(m, e.to(torch.int64) - 1)


def _div_key_e(m_bits: torch.Tensor, e: torch.Tensor):
    """运行时 (key, e)：与 torch_ops.div_value 的读位一致。"""
    special = m_bits == 0x4000
    return (m_bits & 0x3FF) + special.to(torch.int64) * (_DIV_ROWS_COEFF - 1), e


@lru_cache(maxsize=32)
def _div_coeff_table(key: tuple, style: str, device: str) -> torch.Tensor:
    ncols = _DIV_E_HI - _DIV_E_LO + 1
    d_list, c1_len, c2_len, objective = key[1], key[2], key[3], key[4]
    cfg = ApproxConfig(d_list, c1_len, c2_len, objective=objective)
    name = f"{_TABLE_VER}_div_d{'-'.join(map(str, d_list))}_c1-{c1_len}_c2-{c2_len}" \
           f"_{ncols}x{_DIV_E_LO}-{_DIV_E_HI}" + ("" if objective == "max" else f"_obj-{objective}")

    def build():
        ks = torch.arange(_DIV_ROWS_COEFF, dtype=torch.int64).view(-1, 1).expand(-1, ncols)
        es = torch.arange(_DIV_E_LO, _DIV_E_HI + 1, dtype=torch.int64).view(1, -1).expand(_DIV_ROWS_COEFF, -1)
        x = _div_build_inputs(ks.reshape(-1), es.reshape(-1), cfg)
        out = _div_ref(x, cfg, style)
        return _fp16_bits(out).view(_DIV_ROWS_COEFF, ncols)

    patt = _load_or_build(name, build)
    return patt.to(device)


@lru_cache(maxsize=32)
def _div_lut_table(key: tuple, style: str, device: str) -> torch.Tensor:
    """查表模式 (addr, carry, e) 表：key = addr + 2^d1·carry（carry=1 仅 addr=0 可达）。"""
    d1 = key[1][0]
    c1_len, c2_len, objective = key[2], key[3], key[4]
    cfg = ApproxConfig((d1,), c1_len, c2_len, objective=objective)
    ncols = _DIV_E_HI - _DIV_E_LO + 1
    nkeys = 1 << (d1 + 1)
    name = f"{_TABLE_VER}_divlut_d{d1}_style-{style}_{ncols}x{_DIV_E_LO}-{_DIV_E_HI}"

    def build():
        addr = torch.arange(nkeys, dtype=torch.int64)
        carry, a = addr >> d1, addr & ((1 << d1) - 1)
        # v1/v2 共用构造：m = 1 + (a + 0.25)·2^-d1 → bins/位截取都得 (a, 0)；
        # carry=1 → m = 2 - 2^-(d1+2) → 舍入进位，addr=0（(1, a≠0) 行不可达）。
        m = torch.where(carry == 0, 1.0 + (a.to(torch.float64) + 0.25) / (1 << d1),
                        torch.full_like(a.to(torch.float64), 2.0 - 2.0 ** -(d1 + 2)))
        ks = addr.view(-1, 1).expand(-1, ncols)
        es = torch.arange(_DIV_E_LO, _DIV_E_HI + 1, dtype=torch.int64).view(1, -1).expand(nkeys, -1)
        x = torch.ldexp(m.view(-1, 1).expand(-1, ncols).reshape(-1), es.reshape(-1) - 1)
        out = _div_ref(x, cfg, style)
        return _fp16_bits(out).view(nkeys, ncols)

    patt = _load_or_build(name, build)
    return patt.to(device)


def div_value(x: torch.Tensor, cfg: ApproxConfig, style: str = "v2",
              dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """1/x 查表版（与 torch_ops.div_value 逐位一致）。"""
    device = x.device
    ncols = _DIV_E_HI - _DIV_E_LO + 1
    frac, e = torch.frexp(x)
    if cfg.mode == "lut":
        m = frac + frac
        addr, carry = _exp_address_ref(m - 1.0, cfg.d_list[0], style)
        # 参考只用 carry==1 判进位（负 carry 不进位）⇒ key 同此语义，避免越界
        key = addr + (carry == 1).to(torch.int64) * (1 << cfg.d_list[0])
        table = _div_lut_table(_cfg_key(cfg), style, str(device))
    else:
        m_bits = (frac + frac).to(torch.float16).contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
        key, _ = _div_key_e(m_bits, e)
        table = _div_coeff_table(_cfg_key(cfg), style, str(device))
    col = e.to(torch.int64).clamp(_DIV_E_LO, _DIV_E_HI) - _DIV_E_LO
    return _gather_bits(table, key * ncols + col, dtype)


# ---------------------------------------------------------------------------
# 根号：(y_bits&0x7FFF, k) 二维表（全部模式）
# ---------------------------------------------------------------------------

@lru_cache(maxsize=32)
def _sqrt_table(key: tuple, style: str, device: str) -> torch.Tensor:
    d_list, c1_len, c2_len, scale_mode, objective = key[1], key[2], key[3], key[4], key[5]
    cfg = SqrtConfig(d_list, c1_len, c2_len, scale_mode, objective=objective)
    ncols = _SQRT_K_HI - _SQRT_K_LO + 1
    name = f"{_TABLE_VER}_sqrt_d{'-'.join(map(str, d_list))}_c1-{c1_len}_c2-{c2_len}" \
           f"_{scale_mode}_style-{style}_{ncols}x{_SQRT_K_LO}-{_SQRT_K_HI}" \
           + ("" if objective == "max" else f"_obj-{objective}")

    def build():
        table = torch.zeros(_SQRT_KEY_MAX, ncols, dtype=torch.int16)
        # (a) 全 65536 个 FP16 位模式扫描（覆盖 nan 载荷等全部可达 key 的自然 col）：
        #     key/k 由 _normalize4 实算回读，表值由参考实现生成 ⇒ 自洽。
        xs = (torch.arange(1 << 16, dtype=torch.int32)
              .to(torch.int16).view(torch.float16).to(torch.float64))
        y_b, k_nat = _normalize4(xs)
        table[y_b & (_SQRT_KEY_MAX - 1),
              k_nat.clamp(_SQRT_K_LO, _SQRT_K_HI) - _SQRT_K_LO] = _fp16_bits(_sqrt_ref(xs, cfg, style))
        # (b) y∈[1,4) 的 key × 全 k 列（x = y·4^k 构造，_normalize4 精确回读）：
        #     覆盖非 FP16 极端输入（f64 很大/很小）的 k 越界 clamp 情形。
        ks = torch.arange(_SQRT_K_LO, _SQRT_K_HI + 1, dtype=torch.int64)
        y_keys = torch.arange(0x3C00, 0x4400, dtype=torch.int64)
        y_vals = y_keys.to(torch.int16).view(torch.float16).to(torch.float64)
        grid_k = ks.view(1, -1).expand(y_keys.numel(), -1)
        x = torch.ldexp(y_vals.view(-1, 1).expand_as(grid_k).reshape(-1), 2 * grid_k.reshape(-1))
        out = _sqrt_ref(x, cfg, style)
        table[y_keys.view(-1, 1).expand(-1, ncols).reshape(-1),
              grid_k.reshape(-1) - _SQRT_K_LO] = _fp16_bits(out).view(-1)
        return table

    patt = _load_or_build(name, build)
    return patt.to(device)


def sqrt_value(x: torch.Tensor, cfg: SqrtConfig, style: str = "v2",
               dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """√x 查表版（与 torch_ops.sqrt_value 逐位一致）。"""
    ncols = _SQRT_K_HI - _SQRT_K_LO + 1
    y_bits, k = _normalize4(x)
    key = y_bits & (_SQRT_KEY_MAX - 1)
    col = k.clamp(_SQRT_K_LO, _SQRT_K_HI) - _SQRT_K_LO
    table = _sqrt_table(_cfg_key(cfg), style, str(x.device))
    return _gather_bits(table, key * ncols + col, dtype)


# ---------------------------------------------------------------------------
# 乘法：映射 + 乘（mapped 以 FP16 无损存储；乘法精度按乘数 dtype 提升）
# ---------------------------------------------------------------------------

def mul_map_value(operand: torch.Tensor, mapping: torch.Tensor,
                  dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """T2D(operand)（与 torch_ops.mul_map_value 逐位一致）。"""
    return _mul_map_ref(operand, mapping, dtype)


def plain_prod(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a×b（无映射，替代旧链的 float64 乘法）：两操作数 ≤11 位有效时
    float32 无损（与 float64 乘积同值），否则 float64 计算。"""
    if a.dtype in (torch.float16, torch.bfloat16) and b.dtype in (torch.float16, torch.bfloat16):
        return a.to(torch.float32) * b          # 类型提升到 f32 计算，避免额外 cast 内核
    return a.to(torch.float64) * b


def mul_value(operand: torch.Tensor, multiplier: torch.Tensor, mapping: torch.Tensor,
              dtype: torch.dtype = None) -> torch.Tensor:
    """multiplier × T2D(operand)。

    T2D(operand) 恒为 FP16 值（以 float16 无损存储）；乘法计算精度：
    乘数为 fp16/bf16（≤11 位有效）时 float32 即无损（与 float64 参考同值），
    否则 float64（与 torch_ops.mul_value 逐值一致）。dtype 显式给定时强制输出存储。
    """
    mapped = _mul_map_ref(operand, mapping, torch.float16)
    if dtype is not None:
        return (mapped.to(torch.float64) * multiplier).to(dtype)
    if multiplier.dtype in (torch.float16, torch.bfloat16):
        return mapped.to(torch.float32) * multiplier   # 类型提升到 f32 计算，值无损
    return mapped.to(torch.float64) * multiplier
