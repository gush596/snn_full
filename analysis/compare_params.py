"""snn_full vs nonlinearity 精度对比：参数 3333 / 4444，绘图比较。

参数记法 (d1, d2, t1, t2)（nonlinearity 记法）：
- **3333**：d1=d2=t1=t2=3（W=10-d1=7 位段内 t，r=W-t=4 丢弃位）
- **4444**：d1=d2=t1=t2=4（W=6，r=2）

对照方式（复用 nonlinearity 实验流水线，同配置）：
- 倒数：`reciprocal/03_independent_t/run_experiment.py::run(d1,d2,r1,r2)`
  （完整流水线：截断感知系数搜索 + 其整数公式 + FP16 输出量化），曲线用其系数复算。
- 根号：`sqrt/run_t_ablation.py::fit(d2,p,j,r1,r2,d1=d1)`，方法一（x4）；
  对应 snn_full SqrtConfig(x4, D1=d1+1 含指数末位, d2, c1=t1, c2=t2)。
- 指数：nonlinearity 查表 v2（固定 2bit）对照 snn_full 系数模式两组参数。

输出：每组参数一张 3 面板误差图 + 一张两参数同图比较，以及汇总指标表。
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

DEFAULT_NONLIN = HERE.parents[1] / "nonlinearity"

CONFIGS = [(3, 3, 3, 3), (4, 4, 4, 4)]


def relerr(got, truth):
    return np.abs((np.asarray(got, dtype=np.float64) - truth) / truth)


def _load(path: Path, name: str):
    """按文件路径加载模块（避免两边 run_experiment.py 重名冲突）。"""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# nonlinearity 流水线
# ---------------------------------------------------------------------------

def nonlinearity_div(nl: Path, d1, d2, t1, t2):
    w = 10 - d1
    r1, r2 = w - t1, w - t2
    nl_div = _load(nl / "fp16_function_workspace/reciprocal/03_independent_t/run_experiment.py",
                   f"nl_div_runexp_{d1}{d2}{t1}{t2}")
    m = nl_div.run(d1, d2, r1, r2)                       # 其完整流水线
    coef = (nl_div.ROOT / 'results_round_half_up'
            / f'd1_{d1}_d2_{d2}_drop1_{r1}_drop2_{r2}' / 'coefficients.csv')
    t = np.arange(1 << w, dtype=np.int64)
    u = (t + (1 << (r1 - 1))) >> r1
    v = (t + (1 << (r2 - 1))) >> r2
    s1 = 2.0 ** (-d2 - 10 + r1)
    s2 = 2.0 ** (-d2 - 20 + 2 * r2)
    out = np.empty(1024)
    seg = 1 << w
    for row in csv.DictReader(coef.open()):
        i = int(row['segment'])
        y = float(row['C0']) - int(row['m1']) * s1 * u + int(row['m2']) * s2 * v * v
        out[i * seg:(i + 1) * seg] = nl_div.output_fp16(y)
    return out, m


def nonlinearity_sqrt(nl: Path, d1, d2, t1, t2):
    w = 10 - d1
    r1, r2 = w - t1, w - t2
    sqrt_dir = nl / "fp16_function_workspace/sqrt"
    sys.path.insert(0, str(sqrt_dir))                    # 其内部 `from search import solve`
    _load(sqrt_dir / "run_experiment.py", "run_experiment")   # run_t_ablation 依赖 metrics
    ablation = _load(sqrt_dir / "run_t_ablation.py", f"nl_sqrt_ablation_{d1}{d2}{t1}{t2}")
    nl_fit, nl_hw = ablation.fit, ablation.hw
    nseg = 1 << d1
    t = np.arange(1 << w, dtype=np.int64)
    out = np.empty(2048)
    xs = np.empty(2048)
    for p in (0, 1):
        for j in range(nseg):
            row, _A, _B, y = nl_fit(d2, p, j, r1, r2, d1=d1)
            idx = p * 1024 + j * (1 << w)
            out[idx:idx + (1 << w)] = nl_hw(y)
            xs[idx:idx + (1 << w)] = 2.0 ** p * (1.0 + j / nseg + t / 1024.0)
    return out, xs


def nonlinearity_exp(nl: Path, deltas):
    sys.path.insert(0, str(nl))
    import dh_softmax._softmax as ns
    xt = torch.tensor(deltas, dtype=torch.float64)
    return ns._encode_exp(xt, ns._tables(xt.device)[1], version=2).numpy()


# ---------------------------------------------------------------------------
# snn_full 侧
# ---------------------------------------------------------------------------

def snn_div(m_grid, d1, d2, t1, t2):
    cfg = ApproxConfig(d_list=(d1, d2), c1_len=t1, c2_len=t2)
    return T.div_value(torch.tensor(m_grid, dtype=torch.float64), cfg).numpy()


def snn_sqrt(xs, d1, d2, t1, t2):
    cfg = SqrtConfig(d_list=(d1 + 1, d2), c1_len=t1, c2_len=t2, scale_mode="x4")
    return T.sqrt_value(torch.tensor(xs, dtype=torch.float64), cfg).numpy()


def snn_exp(deltas, d1, d2, t1, t2):
    cfg = ApproxConfig(d_list=(d1, d2), c1_len=t1, c2_len=t2)
    return T.exp_value(torch.tensor(deltas, dtype=torch.float64), cfg).numpy()


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nonlinearity-dir", type=Path, default=DEFAULT_NONLIN)
    ap.add_argument("--out-dir", type=Path, default=HERE / "out")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    nl = args.nonlinearity_dir

    m_grid = 1.0 + np.arange(1024) / 1024.0
    truth_div = 1.0 / m_grid
    deltas = np.arange(-14.0, 0.0, 2.0 ** -10)
    truth_e = np.exp2(deltas)

    nl_e = nonlinearity_exp(nl, deltas)
    results = {}   # config -> {"div": [...], "sqrt": [...], "exp": [...]}

    for cfg in CONFIGS:
        d1, d2, t1, t2 = cfg
        tag = "".join(map(str, cfg))
        print(f"\n########## 参数 {tag} = (d1,d2,t1,t2)={cfg} ##########")

        nl_out, metrics = nonlinearity_div(nl, d1, d2, t1, t2)
        snn_out = snn_div(m_grid, d1, d2, t1, t2)
        div_rows = [("nonlinearity", relerr(nl_out, truth_div)),
                    (f"snn_full 系数{tag}", relerr(snn_out, truth_div))]
        print(f"  nonlinearity 自带指标 final_max_relative={metrics['final_max_relative']:.3e}")

        nl_s, xs = nonlinearity_sqrt(nl, d1, d2, t1, t2)
        truth_s = np.sqrt(xs)
        sqrt_rows = [("nonlinearity", relerr(nl_s, truth_s)),
                     (f"snn_full 系数{tag}", relerr(snn_sqrt(xs, d1, d2, t1, t2), truth_s))]

        exp_rows = [("nonlinearity v2 查表(2)", relerr(nl_e, truth_e)),
                    (f"snn_full 系数{tag}", relerr(snn_exp(deltas, d1, d2, t1, t2), truth_e))]

        results[cfg] = {"div": div_rows, "sqrt": sqrt_rows, "exp": exp_rows}

        def show(title, entries):
            print(f"  === {title} ===")
            for label, rel in entries:
                print(f"    {label:<26}{rel.max():>12.3e}{rel.mean():>12.3e}"
                      f"{np.sqrt(np.mean(rel ** 2)):>12.3e}")
        show("1/x", div_rows)
        show("√x", sqrt_rows)
        show("2^δ", exp_rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    # ---- 每组参数一张图（nonlinearity vs snn_full）----
    for cfg in CONFIGS:
        tag = "".join(map(str, cfg))
        d1, d2, t1, t2 = cfg
        fig, axes = plt.subplots(3, 1, figsize=(9, 12))
        panels = [
            (f"倒数 1/x：参数 {tag}（d1={d1},d2={d2},t1={t1},t2={t2}）",
             "m ∈ [1,2)（FP16 网格）", results[cfg]["div"]),
            (f"根号 √x：参数 {tag}（方法一/x4）", "y ∈ [1,4)（FP16 网格）", results[cfg]["sqrt"]),
            (f"指数 2^δ：参数 {tag}", "δ ∈ [-14,0)（FP16 网格）", results[cfg]["exp"]),
        ]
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
        out = args.out_dir / f"params_{tag}_error.png"
        fig.savefig(out, dpi=150)
        print(f"\n图已保存: {out}")

    # ---- 两参数同图比较 ----
    fig, axes = plt.subplots(3, 1, figsize=(9, 12))
    c3333, c4444 = CONFIGS
    panels = [
        ("倒数 1/x：参数 3333 vs 4444", "m ∈ [1,2)（FP16 网格）", "div"),
        ("根号 √x：参数 3333 vs 4444（方法一/x4）", "y ∈ [1,4)（FP16 网格）", "sqrt"),
        ("指数 2^δ：参数 3333 vs 4444", "δ ∈ [-14,0)（FP16 网格）", "exp"),
    ]
    styles = [("tab:blue", "-", "o"), ("tab:red", "-", "x")]
    for ax, (title, xlabel, key) in zip(axes, panels):
        nl_label, nl_rel = results[c3333][key][0]
        ax.plot(nl_rel, label=f"nonlinearity（{nl_label}）", color="tab:gray",
                linewidth=0.9, linestyle="--")
        for (cfg, (c, ls, _m)) in zip(CONFIGS, styles):
            tag = "".join(map(str, cfg))
            label, rel = results[cfg][key][1]
            ax.plot(rel, label=label, color=c, linewidth=0.9, linestyle=ls)
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("|相对误差|")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=9)
    fig.tight_layout()
    out = args.out_dir / "params_compare.png"
    fig.savefig(out, dpi=150)
    print(f"图已保存: {out}")

    # ---- 汇总表 ----
    print("\n================ 精度汇总（max |相对误差|）================")
    print(f"{'算子':<8}{'参数':<8}{'方法':<22}{'max|rel|':>12}{'mean|rel|':>12}{'rms|rel|':>12}")
    for cfg in CONFIGS:
        tag = "".join(map(str, cfg))
        for key, name in (("div", "1/x"), ("sqrt", "√x"), ("exp", "2^δ")):
            for label, rel in results[cfg][key]:
                print(f"{name:<8}{tag:<8}{label:<22}{rel.max():>12.3e}"
                      f"{rel.mean():>12.3e}{np.sqrt(np.mean(rel ** 2)):>12.3e}")


if __name__ == "__main__":
    main()
