"""每算子一张对比图：真值 vs 参数 2222/3333/4444/6666，缩放后数据范围内全部输入。

- 指数 2^f：f ∈ [0,1)（缩放后小数域），全部 FP16 输入；
- 倒数 1/x：x ∈ [1,2)（frexp 缩放后尾数域），全部 FP16 输入；
- 根号 √x：x ∈ [1,4)（4 的幂缩放后域），全部 FP16 输入。

参数记法 (d1,d2,t1,t2)：2222/3333/4444/6666 即四参数同取 2/3/4/6；
根号按 compare_params 约定 x4 模式、D1=d1+1（含指数末位）。
输出均为 FP16（小数末位四舍五入 + 饱和）。
"""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from snn_ops import torch_ops as T                     # noqa: E402
from snn_ops.config import ApproxConfig, SqrtConfig    # noqa: E402

CONFIGS = (2, 3, 4, 6)
COLORS = {2: "tab:blue", 3: "tab:red", 4: "tab:green", 6: "tab:orange"}


def fp16_grid(lo: float, hi: float) -> np.ndarray:
    """[lo, hi) 内全部 FP16 值（升序；排除 -0.0 等负零重复项）。"""
    bits = np.arange(0, 0x10000, dtype=np.uint16)
    vals = bits.view(np.float16).astype(np.float64)
    mask = (vals >= lo) & (vals < hi) & ~((bits & 0x8000) != 0)   # 去掉负号位型（含 -0.0）
    return np.sort(vals[mask])


def build_cases():
    cases = {}
    # 指数：f ∈ [0,1)，2^f
    f = fp16_grid(0.0, 1.0)
    cases["exp"] = dict(
        x=torch.tensor(f, dtype=torch.float64), truth=np.exp2(f),
        xlabel="f ∈ [0,1)（缩放后小数域，FP16 全输入）", ylabel="2^f",
        title="指数 2^f：真值 vs 参数 2222/3333/4444/6666",
        fn=lambda xs, d: T.exp_value(xs, ApproxConfig((d, d), d, d)),
    )
    # 倒数：x ∈ [1,2)
    m = fp16_grid(1.0, 2.0)
    cases["div"] = dict(
        x=torch.tensor(m, dtype=torch.float64), truth=1.0 / m,
        xlabel="x ∈ [1,2)（frexp 缩放后尾数域，FP16 全输入）", ylabel="1/x",
        title="倒数 1/x：真值 vs 参数 2222/3333/4444/6666",
        fn=lambda xs, d: T.div_value(xs, ApproxConfig((d, d), d, d)),
    )
    # 根号：x ∈ [1,4)（x4，D1=d1+1）
    y = fp16_grid(1.0, 4.0)
    cases["sqrt"] = dict(
        x=torch.tensor(y, dtype=torch.float64), truth=np.sqrt(y),
        xlabel="x ∈ [1,4)（4 的幂缩放后域，FP16 全输入）", ylabel="√x",
        title="根号 √x：真值 vs 参数 2222/3333/4444/6666（x4）",
        fn=lambda xs, d: T.sqrt_value(xs, SqrtConfig((d + 1, d), d, d, "x4")),
    )
    return cases


def main():
    out_dir = HERE / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    for key, case in build_cases().items():
        xs = case["x"]
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.plot(xs.numpy(), case["truth"], color="black", linewidth=1.6,
                label="真值", zorder=5)
        for d in CONFIGS:
            got = case["fn"](xs, d).numpy()
            ax.plot(xs.numpy(), got, color=COLORS[d], linewidth=0.9, alpha=0.85,
                    label=f"{d}{d}{d}{d}")
        ax.set_xlabel(case["xlabel"])
        ax.set_ylabel(case["ylabel"])
        ax.set_title(case["title"])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        fig.tight_layout()
        path = out_dir / f"curve_{key}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"图已保存: {path}")


if __name__ == "__main__":
    main()
