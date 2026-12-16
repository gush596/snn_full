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
│   ├── torch_ops.py  # torch 向量化算子（与标量路径逐位一致）
│   ├── fast_ops.py   # 查表快速算子（层路径用，与 torch_ops 逐位一致）
│   └── gpu_map.py    # GPU 映射版（全映射表 gather）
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

# 模型级（上下文替换，退出恢复；scope=softmax/norm/mul/both）
from layers import replace_model
with replace_model(model, cfg, scope="both") as stats:
    output = model(**inputs)                 # 需 eager attention

# GPU 映射版（类比 mm4 maping_gpu）：位抽取 + 表 gather，无逐元素计算
from snn_ops import gpu_map
out = gpu_map.div_map_value(x, cfg.division)          # 1/x（exp_map_value / sqrt_map_value 同）

# 汇总测评：一条命令测 GLUE / MMLU 多数据集
#   python3 -m eval.run_eval --suite all --smoke     （离线冒烟）
#   python3 -m eval.run_eval --suite all --limit 100 （真实数据）
```

说明：

- **输出约定**：指数/除法/根号的输出均为 FP16——小数末位四舍五入（half-up）+
  进位传播（含指数舍入进位），**超 FP16 上限饱和为 ±65504**（不产生越界/inf）；
  求值链路（整数乘法 + 2^n 移位）本身无损，
  误差只来自量化点（C0 FP16、m1/m2 整数码、t1/t2 输入截取）。
- **GPU 映射版**（`snn_ops/gpu_map.py`）：全映射表按参数落盘缓存于 `snn_ops/gpu_tables/`，
  运行时先查表 load、无表才建表（FP16 位模式 uint16，128KB/算子/配置）。
- `replace_attention_mul` 捕获 `torch.matmul`（eager 注意力路径）；融合 SDPA / FlashAttention
  在核内做乘法，需改用 eager 实现。`nn.Linear` 走 `F.linear`，由 `replace_linear_mul` 处理。
- 近似算子精度：拟合误差 <5e-4（系数模式），查表模式为 5 位表固有粗精度；T2D3 映射约 1% 量级。
- **层路径性能**（`snn_ops/fast_ops.py`）：layers/ 的 softmax/rmsnorm/silu 走查表快速算子
  （重链离线折叠为 (key, scale) 二维表/全映射表，运行时 1 次 gather）+ FP16 值张量
  float16 紧凑存储 + silu 两支共用 exp/div——**与旧 float64 链逐位一致**
  （tests/test_fast_ops.py 全量位模式 + 层路径新旧对照），CPU 实测 softmax 4×、
  silu 7.4×、分配内存 3.6~5.8×（analysis/bench_speed.py；GPU 收益更大，旧链
  大量 float64 运算在 GPU 上为 1/32 速率）。
- GPU 映射版（`snn_ops/gpu_map.py`）：exp/div/sqrt 用 65536 项输入位模式→输出值全映射表
  （256KB/算子/配置，由 torch_ops 逐项生成，逐位一致）；乘法用 1024 项同构性表（mm3 同款）。
  纯 gather 语义，CPU/CUDA 一致；tests/test_gpu_map.py 全量位模式回归。
- 测试：`for f in tests/test_*.py; do python3 $f; done`（无需 pytest；无 torch 时 torch 相关测试自动跳过）。
- 测评：`python3 -m eval.run_eval --suite all`（GLUE 7 任务 + MMLU；case 消融 base/softmax/norm/mul/snn；
  profile default/3333/4444；`--smoke` 离线冒烟）。数据兼容层（glue_data/glue_metrics）移植自 mm4/testfull。
