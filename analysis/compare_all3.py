"""系数全取 3 的同配置精度对比：snn_full vs nonlinearity（复用对方实验流水线）。

配置（nonlinearity 记法）：t1 = t2 = 3、d1 = 3、d2 = 3。
- 倒数：直接调用 reciprocal/03_independent_t/run_experiment.py::run(3, 3, 4, 4)
  （其完整流水线：截断感知系数搜索 + 其整数公式 + FP16 输出量化），曲线用其系数复算。
- 根号：调用 sqrt/run_t_ablation.py::fit（d=3, r1=r2=4, d1=3），方法一（x4）；
  对应 snn_full SqrtConfig(x4, D1=4 含指数末位, d2=3, c1=c2=3)。
- 指数：snn_full 系数模式 (3,3,3,3) 对照 (3,7,7,7) 与 nonlinearity 查表 v2。
"""

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from snn_ops import torch_ops as T                     # noqa: E402
from snn_ops.config import ApproxConfig, SqrtConfig    # noqa: E402

DEFAULT_NONLIN = HERE.parents[1] / ".openclaw/tmp/nonlinearity"

D1, D2, T1, T2 = 3, 3, 3, 3
W = 10 - D1                    # 段内 t 位宽 = 7
R1 = R2 = W - T1               # 丢弃位 = 4（t 就近舍入到 3 位）


def relerr(got, truth):
    return np.abs((np.asarray(got, dtype=np.float64) - truth) / truth)


def _load(path: Path, name: str):
    """按文件路径加载模块（避免两边 run_experiment.py 重名冲突）。"""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def nonlinearity_div(nl: Path):
    nl_div = _load(nl / "fp16_function_workspace/reciprocal/03_independent_t/run_experiment.py",
                   "nl_div_runexp")
    m = nl_div.run(D1, D2, R1, R2)                       # 其完整流水线
    coef = (nl_div.ROOT / 'results_round_half_up'
            / f'd1_{D1}_d2_{D2}_drop1_{R1}_drop2_{R2}' / 'coefficients.csv')
    t = np.arange(1 << W, dtype=np.int64)
    u = (t + (1 << (R1 - 1))) >> R1
    v = (t + (1 << (R2 - 1))) >> R2
    s1 = 2.0 ** (-D2 - 10 + R1)
    s2 = 2.0 ** (-D2 - 20 + 2 * R2)
    out = np.empty(1024)
    for row in csv.DictReader(coef.open()):
        i = int(row['segment'])
        y = float(row['C0']) - int(row['m1']) * s1 * u + int(row['m2']) * s2 * v * v
        out[i * 128:(i + 1) * 128] = nl_div.output_fp16(y)
    return out, m


def nonlinearity_sqrt(nl: Path):
    sqrt_dir = nl / "fp16_function_workspace/sqrt"
    sys.path.insert(0, str(sqrt_dir))                    # 其内部 `from search import solve`
    _load(sqrt_dir / "run_experiment.py", "run_experiment")   # run_t_ablation 依赖 metrics
    ablation = _load(sqrt_dir / "run_t_ablation.py", "nl_sqrt_ablation")
    nl_fit, nl_hw = ablation.fit, ablation.hw
    nseg = 1 << D1
    t = np.arange(1 << W, dtype=np.int64)
    out = np.empty(2048)
    xs = np.empty(2048)
    for p in (0, 1):
        for j in range(nseg):
            row, _A, _B, y = nl_fit(D2, p, j, R1, R2, d1=D1)
            idx = p * 1024 + j * 128
            out[idx:idx + 128] = nl_hw(y)
            xs[idx:idx + 128] = 2.0 ** p * (1.0 + j / nseg + t / 1024.0)
    return out, xs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nonlinearity-dir", type=Path, default=DEFAULT_NONLIN)
    ap.add_argument("--out-dir", type=Path, default=HERE / "out")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 1/x ----------
    nl_out, metrics = nonlinearity_div(args.nonlinearity_dir)
    m_grid = 1.0 + np.arange(1024) / 1024.0
    truth = 1.0 / m_grid
    snn_out = T.div_value(torch.tensor(m_grid, dtype=torch.float64),
                          ApproxConfig(d_list=(D1, D2), c1_len=T1, c2_len=T2)).numpy()
    rows = [("nonlinearity (3,3,3,3)", relerr(nl_out, truth)),
            ("snn_full 系数(3,3,3,3)", relerr(snn_out, truth))]
    div_rows, div_curves = rows, dict(rows)

    # ---------- √x ----------
    nl_s, xs = nonlinearity_sqrt(args.nonlinearity_dir)
    truth_s = np.sqrt(xs)
    snn_s = T.sqrt_value(torch.tensor(xs, dtype=torch.float64),
                         SqrtConfig(d_list=(D1 + 1, D2), c1_len=T1, c2_len=T2,
                                    scale_mode="x4")).numpy()
    sqrt_rows = [("nonlinearity (3,3,3,3)", relerr(nl_s, truth_s)),
                 ("snn_full 系数(4,3,3,3)x4", relerr(snn_s, truth_s))]

    # ---------- 2^δ ----------
    deltas = np.arange(-14.0, 0.0, 2.0 ** -10)
    truth_e = np.exp2(deltas)
    xt = torch.tensor(deltas, dtype=torch.float64)
    cfg_small = ApproxConfig(d_list=(D1, D2), c1_len=T1, c2_len=T2)
    cfg_big = ApproxConfig(d_list=(3, 7), c1_len=7, c2_len=7)
    sys.path.insert(0, str(args.nonlinearity_dir))
    import dh_softmax._softmax as ns
    nl_e = ns._encode_exp(xt, ns._tables(xt.device)[1], version=2).numpy()
    exp_rows = [("nonlinearity v2 查表(2)", relerr(nl_e, truth_e)),
                ("snn_full 系数(3,3,3,3)", relerr(T.exp_value(xt, cfg_small).numpy(), truth_e)),
                ("snn_full 系数(3,7,7,7)", relerr(T.exp_value(xt, cfg_big).numpy(), truth_e))]

    # ---------- 输出 ----------
    def show(title, entries):
        print(f"\n=== {title} ===")
        print(f"{'方法':<28}{'max|rel|':>12}{'mean|rel|':>12}{'rms|rel|':>12}")
        for label, rel in entries:
            print(f"{label:<28}{rel.max():>12.3e}{rel.mean():>12.3e}"
                  f"{np.sqrt(np.mean(rel ** 2)):>12.3e}")

    show("1/x", div_rows)
    print(f"  （nonlinearity 自带指标 final_max_relative={metrics['final_max_relative']:.3e}）")
    show("√x", sqrt_rows)
    show("2^δ", exp_rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(3, 1, figsize=(9, 12))
    panels = [("倒数 1/x：系数全取 3（d1=3,d2=3,t1=t2=3）", "m ∈ [1,2)（FP16 网格）", div_rows),
              ("根号 √x：系数全取 3（方法一/x4）", "y ∈ [1,4)（FP16 网格）", sqrt_rows),
              ("指数 2^δ：系数全取 3 对照", "δ ∈ [-14,0)（FP16 网格）", exp_rows)]
    colors = ["tab:blue", "tab:red", "tab:green"]
    for ax, (title, xlabel, entries) in zip(axes, panels):
        for c, (label, rel) in zip(colors, entries):
            ax.plot(rel, label=label, color=c, linewidth=0.9)
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("|相对误差|")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=9)
    fig.tight_layout()
    out = args.out_dir / "all3_error.png"
    fig.savefig(out, dpi=150)
    print(f"\n图已保存: {out}")


if __name__ == "__main__":
    main()
