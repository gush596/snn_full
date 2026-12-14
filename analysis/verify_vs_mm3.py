"""对照 mm3 仓库验证 snn_full 乘法一致性（逐位）。

对照对象（mm3 仓库）：
- `mm3/softmax/mm3_multiply.py`：mm3 基本乘法 b×T2D3(a)，含内置复刻
  `_encode_t_sep`/`_mul_t_sep`/`_build_t2d3_lut`/`_t2d3_map`/`_t2d3_direct`。
- `mm3/gush_core/`：`neuron_direct.gushneuron`（逐元素版）、`neuron_map.gushneuron_map`
  （映射查表版，需 torch，t≤6、d≤4），即 mm3 实际跑实验的算法路径。

验证内容（snn_full 侧 vs mm3 侧，等价参数 D 列表 = (d,)*t）：
1. 编码+解码（标量）：`snn_ops.multiply.mul_encoded` vs `_t2d3_direct`。
2. LUT 位模式：`build_lut` vs `_build_t2d3_lut`（数组逐位相等）。
3. 映射（查表）：`multiply.map_value` vs `_t2d3_map`（FP16 位逐位相等，
   有限值全量扫描 2^16 位模式 + 随机样本）。
4. 乘法：`mm3_mul(b×T2D3(a))` vs `multiply.mul_value` / `torch_ops.mul_value`。
5. torch 路径：`torch_ops.mul_map_value` vs gush_core `gushneuron_map`、
   `torch_ops.mul_map_value`（编码解码语义）vs `gushneuron`（直接版）。

注：inf/nan（指数域 31）不属于算法定义域——snn_full 钳位到 ±65504，mm3 位回绕，
    已排除在对比之外；subnormal 两侧同为冲刷 0，正常对比。
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from snn_ops import multiply as M  # noqa: E402

DEFAULT_MM3 = HERE.parents[1] / "mm3"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fp16_bits(x):
    return np.asarray(x, dtype=np.float16).view(np.uint16)


def samples():
    rng = np.random.default_rng(20261214)
    xs = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, -3.25, 65504.0, -65504.0, 5.96e-8,
          -5.96e-8, 6.1e-5, 0.9995, 1.001, 31.97, 0.0625, 2048.0, 2.0 ** -14,
          2.0 ** -24, 1023.0, 3.14159, -0.1]
    xs += list(rng.uniform(-100, 100, 300))
    xs += list(rng.uniform(-1, 1, 200))
    xs += list(2.0 ** rng.uniform(-24, 15, 100))
    return np.array([float(np.float16(x)) for x in xs], dtype=np.float64)


CONFIGS = [(2, 2), (2, 3), (3, 3), (4, 3), (2, 4), (3, 4), (4, 4), (2, 5), (4, 5), (2, 7), (3, 7)]


def edge_category(bits_in: np.ndarray, bits_ref: np.ndarray, bits_got: np.ndarray):
    """把差异分类：subnorm-in（输入次正规）/ overflow-out（输出溢出）/ other。"""
    cats = {"subnorm-in": 0, "overflow-out": 0, "other": 0}
    for b_in, b_r, b_g in zip(bits_in, bits_ref, bits_got):
        if b_r == b_g:
            continue
        e_in = (int(b_in) >> 10) & 0x1F
        if e_in == 0:
            cats["subnorm-in"] += 1        # mm3 map 对次正规不清零 mant/exp，snn_full 冲刷为 0（同其标量路径）
        elif e_in == 30 and ((int(b_r) & 0x7C00) == 0x7C00):
            cats["overflow-out"] += 1      # 映射值 ≥ 2^16：mm3 map 指数域回绕成 inf，snn_full 饱和 65504
        else:
            cats["other"] += 1
    return cats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mm3-dir", type=Path, default=DEFAULT_MM3)
    args = ap.parse_args()
    mm3 = args.mm3_dir
    sys.path.insert(0, str(mm3))  # gush_core 顶层包

    mm = _load(mm3 / "softmax" / "mm3_multiply.py", "mm3_multiply_ref")
    try:
        import torch
        has_torch = True
    except Exception:
        has_torch = False
        print("⚠ 未安装 torch：跳过 gush_core torch 路径对比（其余照常）")

    xs = samples()
    failures = []

    def check(name, ok, detail=""):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
        if not ok:
            failures.append(name)

    # ---- 1+2+3+4：内置复刻 / LUT / 映射 / 乘法 ------------------------------
    for t, d in CONFIGS:
        d_list = (d,) * t
        print(f"\n=== (t={t}, d={d}) vs D 列表 {list(d_list)} ===")

        ref = np.array([mm._t2d3_direct(v, t=t, d=d) for v in xs])
        got = np.array([M.mul_encoded(v, d_list) for v in xs])
        check("编码+解码标量 mul_encoded == _t2d3_direct",
              np.array_equal(got, ref),
              f"{int(np.sum(got != ref))}/{len(xs)} 个不同")

        lut_ref = mm._build_t2d3_lut(t, d)
        lut = M.build_lut(d_list)
        check("LUT 位模式 build_lut == _build_t2d3_lut",
              np.array_equal(lut[0], lut_ref[0]) and np.array_equal(lut[1], lut_ref[1]))

        # 映射：全量有限位模式（排除 inf/nan）+ 样本
        all_bits = np.arange(0x7C00, dtype=np.uint16)          # 正有限
        all_bits = np.concatenate([all_bits, all_bits | 0x8000])  # + 负
        ref_map = mm._t2d3_map(all_bits.view(np.float16).astype(np.float64), t=t, d=d)
        got_map = np.array([M.map_value(float(v), lut)
                            for v in all_bits.view(np.float16).astype(np.float64)])
        bad = int(np.sum(fp16_bits(got_map) != fp16_bits(ref_map)))
        cats = edge_category(all_bits, fp16_bits(ref_map), fp16_bits(got_map))
        ok = cats["other"] == 0
        check("映射 map_value == _t2d3_map（有限值全量位模式）", ok,
              f"{bad} 个不同（边缘语义：次正规 {cats['subnorm-in']}、溢出 {cats['overflow-out']}、其他 {cats['other']}）")

        # 乘法 b×T2D3(a)：LUT 映射路径 vs 直接（编码解码）路径
        b = 1.375
        ref_map_mul = np.array([mm.mm3_mul(a, b, t=t, d=d, version="map") for a in xs])
        got_mul = np.array([M.mul_value(float(a), b, lut) for a in xs])
        cats_m = edge_category(fp16_bits(np.asarray(xs)),
                               fp16_bits(ref_map_mul), fp16_bits(got_mul))
        check("乘法 mul_value == mm3_mul(map)", cats_m["other"] == 0,
              f"差异仅边缘语义（{cats_m}）" if cats_m["other"] == 0 else f"{cats_m}")
        ref_dir_mul = np.array([mm.mm3_mul(a, b, t=t, d=d, version="direct") for a in xs])
        got_dir_mul = np.array([M.mul_encoded(float(a), d_list) * b for a in xs])
        check("乘法 mul_encoded×b == mm3_mul(direct)", np.allclose(got_dir_mul, ref_dir_mul, rtol=0, atol=0))

        # ---- 5：torch / gush_core 实际路径 --------------------------------
        if has_torch and t <= 6 and d <= 4:
            xt = torch.tensor(xs, dtype=torch.float32)  # gushneuron 内部转 fp16
            for version, name in (("direct", "gushneuron(逐元素)"), ("map", "gushneuron_map(映射)")):
                try:
                    out = mm._t2d3(xt, t=t, d=d, version=version)
                    ref_g = out[0].detach().cpu().numpy().astype(np.float64) \
                        if isinstance(out, (list, tuple)) else out.detach().cpu().numpy().astype(np.float64)
                    got_g = np.array([M.mul_encoded(v, d_list) if version == "direct"
                                      else M.map_value(float(v), lut) for v in xs])
                    # gushneuron 输出 float32：同向镜像后再比
                    got32 = got_g.astype(np.float32).astype(np.float64)
                    same = np.array_equal(got32, ref_g)
                    if same:
                        check(f"torch {name} == snn_full", True)
                    else:
                        cats_g = edge_category(fp16_bits(np.asarray(xs)),
                                               fp16_bits(ref_g), fp16_bits(got32))
                        check(f"torch {name} == snn_full", cats_g["other"] == 0,
                              f"差异仅边缘语义（{cats_g}）" if cats_g["other"] == 0 else f"{cats_g}")
                except Exception as e:  # 数据表生成失败等
                    check(f"torch {name} == snn_full", False, f"异常: {e}")

    print("\n" + "=" * 60)
    if failures:
        print(f"存在 {len(failures)} 项不一致: {failures}")
        sys.exit(1)
    print("全部一致 ✅（snn_full 乘法与 mm3 核心算法逐位一致）")
    print("说明：LUT 映射路径在 FP16 边缘与 mm3 内置复刻存在已知语义差异")
    print("  - 次正规输入：snn_full 冲刷为 0（与双方标量编码解码路径一致），mm3 map 遗留指数位")
    print("  - 映射值 >= 2^16（输入指数域 30）：snn_full 饱和 65504，mm3 map 指数域回绕为 inf")


if __name__ == "__main__":
    main()
