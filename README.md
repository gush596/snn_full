# snn_full

融合 mm4（乘法 SNN 化）与 nonlinearity（指数 / 除法 / 根号）的统一 SNN 算子库。

- 统一参数体系：乘法 D 列表 `[D1,...,DT]`；指数/除法/根号 D 列表（1 元素查表+进位，2 元素系数表+LOD）。
- 统一拟合流程：泰勒展开一阶/二阶导数范围 → 2^n 缩放 → 0..2^d2-1。
- 主函数集中配置各层替换开关（线性/注意力乘法、softmax 乘法、rmsnorm 乘法、指数/除法/根号参数、silu）。
- torch 向量化算子与标量参考实现**逐位一致**（float64）。

任务与进度见 [TODO.md](TODO.md)。

## 结构

```
snn_full/
├── snn_ops/          # 算子核心（融合后的统一实现）
│   ├── config.py     # 主函数：所有开关与参数集中配置
│   ├── bitutils.py   # FP16 位操作（编码/LOD/进位/拼装）
│   ├── multiply.py   # D 列表乘法（原 T2D3 泛化）
│   ├── exp.py        # 指数（查表+进位 / 系数表+LOD 两模式）
│   ├── reciprocal.py # 除法
│   ├── sqrt.py       # 根号（指数末位读取、两种缩放）
│   ├── silu.py       # silu（x·σ(x)，复用乘法/指数/除法）
│   ├── fitting.py    # 泰勒拟合流程（导数范围→2^n→0..2^d2-1）
│   ├── tables.py     # 配置→系数表缓存 + exp/div/sqrt 统一调度
│   └── torch_ops.py  # torch 向量化算子（与标量路径逐位一致）
├── layers/           # 模型层替换（softmax / rmsnorm / linear+attention）
└── tests/            # 单元测试（对照原实现 / 参考实现精度）
```

## 快速上手

```python
import torch
from snn_ops.config import main_config
from layers import sn_softmax, sn_rmsnorm, sn_linear, sn_attention, \
    replace_linear_mul, replace_rmsnorm, replace_attention_mul

cfg = main_config(                      # 所有开关与参数集中在这里
    mul_d_list=(3, 3),                  # 乘法 D 列表
    exp_d_list=(3, 7), exp_c1_len=7, exp_c2_len=7,        # 指数（2 元素 = 系数模式）
    division_d_list=(3, 7), division_c1_len=7, division_c2_len=7,
    sqrt_d_list=(3, 7), sqrt_c1_len=7, sqrt_c2_len=7,
    sqrt_scale_mode="x4",               # "x4"：[1,4) 含指数末位；"x2"：[1,2)×√2
)
print(cfg.summary())

# 函数式
probs = sn_softmax(scores, dim=-1, cfg=cfg)          # 近似 softmax
xn = sn_rmsnorm(x, weight, 1e-6, cfg=cfg)            # 近似 rmsnorm
y = sn_linear(x, w, b, cfg=cfg)                      # T2D3 映射乘法的线性层
out = sn_attention(q, k, v, cfg=cfg)                 # eager 注意力整体替换

# 模型级（上下文替换，退出恢复）
with replace_linear_mul(model, cfg=cfg) as stats:
    with replace_rmsnorm(model, cfg=cfg):
        with replace_attention_mul(cfg=cfg):
            output = model(**inputs)                 # 需 eager attention
```

说明：

- **输出约定**：指数/除法/根号的输出均为 FP16——小数末位四舍五入（half-up）+
  进位传播（含指数舍入进位）；求值链路（整数乘法 + 2^n 移位）本身无损，
  误差只来自量化点（C0 FP16、m1/m2 整数码、t1/t2 输入截取）。
- `replace_attention_mul` 捕获 `torch.matmul`（eager 注意力路径）；融合 SDPA / FlashAttention
  在核内做乘法，需改用 eager 实现。`nn.Linear` 走 `F.linear`，由 `replace_linear_mul` 处理。
- 近似算子精度：拟合误差 <5e-4（系数模式），查表模式为 5 位表固有粗精度；T2D3 映射约 1% 量级。
- 测试：`for f in tests/test_*.py; do python3 $f; done`（无需 pytest；无 torch 时 torch 相关测试自动跳过）。
