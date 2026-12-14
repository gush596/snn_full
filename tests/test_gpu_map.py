"""gpu_map（GPU 映射版）与 torch_ops / 标量路径的逐位一致性测试。

- 指数 / 除法 / 根号：全量 65536 个 FP16 位模式逐位比对（多个配置）。
- 乘法：全量位模式 + 随机样本（多组 D 列表），对照 torch_ops.mul_map_value。
- CUDA 可用时在 GPU 上复测（gather 语义与 CPU 相同）。
- 速度抽查：映射版相对 torch_ops 计算路径的加速比打印（参考值）。
"""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snn_ops import gpu_map as G                      # noqa: E402
from snn_ops import torch_ops as T                   # noqa: E402
from snn_ops.config import ApproxConfig, SqrtConfig   # noqa: E402

PATTERNS = (torch.arange(1 << 16, dtype=torch.int32)
            .to(torch.int16).view(torch.float16).to(torch.float64))

APPROX_CFGS = [
    ApproxConfig((3, 3), 3, 3),
    ApproxConfig((4, 4), 4, 4),
    ApproxConfig((3, 7), 7, 7),
    ApproxConfig((2,), 2, 2),        # 1 元素查表模式
]
SQRT_CFGS = [
    SqrtConfig((4, 3), 3, 3, "x4"),
    SqrtConfig((5, 4), 4, 4, "x4"),
    SqrtConfig((3, 7), 7, 7, "x2"),
    SqrtConfig((3,), 3, 3, "x2"),    # 1 元素查表模式
]
MUL_CFGS = [((3, 3), True), ((3, 3, 3, 3), True), ((4, 4, 4, 4), True), ((2, 5), False)]


def _same(got: torch.Tensor, want: torch.Tensor) -> bool:
    """逐值一致（nan-aware）：gpu_map 输出 float32，参考输出 float64（FP16 精度）。"""
    g = got.to(torch.float64)
    return bool(((g == want) | (g.isnan() & want.isnan())).all())


def test_exp_div_sqrt_all_patterns(device: str = "cpu"):
    x = PATTERNS.to(device)
    for cfg in APPROX_CFGS:
        assert _same(G.exp_map_value(x, cfg), T.exp_value(x, cfg)), f"exp 不一致: {cfg}"
        assert _same(G.div_map_value(x, cfg), T.div_value(x, cfg)), f"div 不一致: {cfg}"
        print(f"  [PASS] exp/div 全量位模式 vs torch_ops —— {cfg}")
    for cfg in SQRT_CFGS:
        assert _same(G.sqrt_map_value(x, cfg), T.sqrt_value(x, cfg)), f"sqrt 不一致: {cfg}"
        print(f"  [PASS] sqrt 全量位模式 vs torch_ops —— {cfg}")


def test_mul_all_patterns(device: str = "cpu"):
    x = PATTERNS.to(device)
    for d_list, use_round in MUL_CFGS:
        mapping = G.mul_map_table(tuple(d_list), use_round, device)
        got = G.mul_map_value(x, mapping)
        want = T.mul_map_value(x, T.mul_mapping(tuple(d_list), use_round, device))
        assert _same(got, want), f"mul 不一致: {d_list}"
        print(f"  [PASS] mul 全量位模式 vs torch_ops —— D 列表 {list(d_list)}")


def test_scalar_consistency():
    """抽样对照标量 tables.py（浮点值相等，FP16 位级）。"""
    from snn_ops.tables import div_value as div_scalar
    from snn_ops.tables import exp_value as exp_scalar
    from snn_ops.tables import sqrt_value as sqrt_scalar
    idx = torch.arange(0, 1 << 16, 61)
    x = PATTERNS[idx]
    cfg = ApproxConfig((3, 3), 3, 3)
    ok = 0
    for v, got in zip(x.tolist(), G.exp_map_value(x, cfg).tolist()):
        if v != v or v in (float("inf"), float("-inf")):
            continue
        want = exp_scalar(v, cfg)
        assert got == want or (want != want and got != got), (v, got, want)
        ok += 1
    scfg = SqrtConfig((4, 3), 3, 3, "x4")
    for v, got in zip(x.tolist(), G.sqrt_map_value(x, scfg).tolist()):
        if v != v or v <= 0 or v in (float("inf"), float("-inf")):
            continue
        want = sqrt_scalar(v, scfg)
        assert got == want, (v, got, want)
        ok += 1
    for v, got in zip(x.tolist(), G.div_map_value(x, cfg).tolist()):
        if v != v or v <= 0 or v in (float("inf"), float("-inf")):
            continue
        want = div_scalar(v, cfg)
        assert got == want, (v, got, want)
        ok += 1
    print(f"  [PASS] 与标量 tables.py 抽样一致 —— {ok} 个有限样本")


def test_speed(device: str = "cpu"):
    x = PATTERNS.to(device)
    cfg = ApproxConfig((3, 7), 7, 7)
    G.exp_map_value(x[:8], cfg)          # 预热建表
    t0 = time.perf_counter()
    for _ in range(3):
        G.exp_map_value(x, cfg)
    t_map = (time.perf_counter() - t0) / 3
    t0 = time.perf_counter()
    for _ in range(3):
        T.exp_value(x, cfg)
    t_ref = (time.perf_counter() - t0) / 3
    print(f"  [INFO] exp 65536 值：映射版 {t_map * 1e3:.1f}ms vs 计算版 {t_ref * 1e3:.1f}ms"
          f"（{t_ref / t_map:.1f}×，{device}）")


def main():
    print("=== gpu_map 逐位一致性（CPU）===")
    test_exp_div_sqrt_all_patterns()
    test_mul_all_patterns()
    test_scalar_consistency()
    test_speed()
    if torch.cuda.is_available():
        print("=== gpu_map 逐位一致性（CUDA）===")
        test_exp_div_sqrt_all_patterns("cuda")
        test_mul_all_patterns("cuda")
        test_speed("cuda")
    else:
        print("  [SKIP] 无 CUDA 设备（gather 语义与 CPU 相同）")
    print("全部通过 ✅")


if __name__ == "__main__":
    main()
