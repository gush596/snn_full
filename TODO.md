# snn_full — 融合项目任务清单（TODO）

> 目标：融合 [mm4](https://github.com/gush596/mm4)（乘法 SNN 化 + 简易 softmax）与
> [nonlinearity](https://github.com/gush596/nonlinearity)（非线性算子：指数 / 除法 / 根号），
> 重组代码结构，统一参数配置，扩展功能。
> **每完成一部分，更新本文件进度并 push 到本仓库。**
## 〇、现状调研（已完成）

- [x] mm4 核心乘法：`gush_core/neuron_map*.py`、`softmax/mm3_multiply.py`
  - `_encode_t_sep(value, numlen=D, use_round, t=T)`：FP16 → 符号 + T 个周期、每周期 D 位尾数脉冲；
    周期间用 LOD（`_find_first_one`）找剩余尾数第一个 1，指数下移 `pos + numlen`；末周期带进位舍入。
  - `_mul_t_sep`：按 `2^(exp-15) × num` 逐周期求和；`_build_t2d3_lut` 建 FP16 尾数 LUT；
    `t2d3_shift_add` 用移位加法模拟乘法。
- [x] 指数：`nonlinearity/dh_softmax/softmax_v1|v2/__init__.py`（`exponent_address`）+ `_softmax.py::_encode_exp`
  - 查表方案（D=1 元素）：fraction → 2bit 地址（v1 按 FP16 舍入、v2 四分位）+ **进位**到指数位；
    `packed = ((n+15) << 10) | (table[addr] << 5)` 直接组装 FP16。
- [x] 除法（倒数）：`_reciprocal.py` + `fp16_function_workspace/reciprocal/`
  - 分段二次模型：尾数高 d1 位分段，段内局部 t（10-d1 位）→ 舍入到 t1/t2 位（`_round_local_input` 保进位）；
    C0 - m1·2^(-d2-10)·t1 + m2·2^(-d2-20)·t2²；系数表 CSV。
- [x] 根号：`_rmsnorm.py::_scaled_sqrt` + `fp16_function_workspace/sqrt/`
  - frexp 归一化 → 指数奇偶（指数位最后一位）选区间；方法一：[1,4) 整体（D1 位含指数位末位）；
    方法二：两个区间都缩放到 [1,2)，上半区间结果乘 FP16 √2 常数 181/128。
- [x] 拟合思路（fp16_function_workspace 报告）：泰勒展开一阶/二阶导数范围 → 缩放到 2^n（n 整数）
  → 局部区间缩放到 0..2^d2-1，整数系数 m1/m2，k1/k2 移位。

## 一、统一参数配置（核心改造）

- [x] **乘法**：`(T, D)` → **D 列表 `[D1, D2, ..., DT]`**（列表长度即周期数 T，各周期允许不同 d；可只含 1 个值）。
      ✅ 已实现（`snn_ops/multiply.py::MulSpec/encode_periods/build_lut`），7 项测试全过，与原 mm4 逐位一致。
- [x] **指数 / 除法 / 根号**：D 列表仅 1 或 2 个元素：
  - ✅ 指数已实现（`snn_ops/exp.py`）：1 元素查表+进位（v1 FP16 舍入 / v2 四分位中点向上，d1=2 与原实现逐位一致）；
    2 元素系数表+LOD 取位（一次项移 2^(w-1-p)、二次项移 2^(2(w-1-p))，移位影响不同）。
  - **1 元素**：执行原指数查表方案（含**进位**操作）。
  - **2 元素 `[d1, d2]`**：查**系数表**（c1 一次项、c2 二次项），然后类似乘法的 **LOD** 找后面第一个 1，
    选定需要的位宽（一次项 t1 位、二次项 t2 位），按指定位宽计算。
    ⚠️ 第一个 1 的位置不同 → 后续移位 bit 数不同，**一次项与二次项的移位影响不同**（线性移 s、二次移 2s 量级）。
    ✅ **用户已确认此约定（2026-12-11）**；✅ 指数/除法/根号均已实现（exp.py / reciprocal.py / sqrt.py）。
  - 参数附加：c1、c2 的长度（t1、t2）。
- [x] **根号特殊处理**：D1 位**从指数位的末尾开始读取**（[1,4) 区间含指数位最后一位）。✅ sqrt.py x4 模式
- [x] **拟合统一**（`fitting.py`）：✅ 已实现——泰勒一阶/二阶导数范围 → 2^n 整数缩放（max·2^n ≤ 2^d2-1）
  → 系数整数码值0..2^d2-1；按运行时 LOD 取位规则（c1_len/c2_len 截取）完整枚举搜索（优于原剪枝搜索）。
  exp/div/sqrt 共用；指数/倒数/根号拟合误差已验证（<5e-4），符号约定自动识别（倒数 C1≤0、根号 C2≤0）。

## 二、指数 / 根号的两种选择（缩放方案开关）

- [x] 模式 A（"x2"，原方法二）：都缩放到 **[1,2)**，上半区间结果乘固定值 **√2**（FP16 常数 181/128）。✅ sqrt.py
- [x] 模式 B（"x4"，原方法一）：缩放到 **[1,4)**，获取 D1 bit 脉冲时**包含指数位最后一位**
  （地址 = [指数 LSB, 尾数高 D1-1 位]，t = 11-D1 位，每段独立系数）。✅ sqrt.py

## 三、代码结构重组

- [x] 新结构骨架已建立（snn_ops/bitutils.py、multiply.py、config.py，tests/test_multiply.py）：
  ```
  snn_full/
  ├── snn_ops/          # 算子核心（融合后的统一实现）
  │   ├── config.py     # 主函数：所有开关与参数集中配置
  │   ├── bitutils.py   # FP16 位操作（编码/LOD/进位/拼装）
  │   ├── multiply.py   # D 列表乘法（原 T2D3 泛化）
  │   ├── exp.py        # 指数（查表+进位 / 系数表+LOD 两模式）
  │   ├── reciprocal.py # 除法
  │   ├── sqrt.py       # 根号（指数末位读取、两模式）
  │   ├── silu.py       # silu（x·σ(x)，复用乘法/指数/除法）
  │   └── fitting.py    # 泰勒拟合流程（导数范围→2^n→0..2^d2-1）
  ├── layers/           # 模型层替换（softmax / rmsnorm / linear+attention）
  ├── tests/            # 单元测试（对照原实现精度）
  └── TODO.md
  ```
- [x] 从 mm4、nonlinearity 搬运并去重核心逻辑，删掉无关脚本堆砌。
  ✅ softmax/rmsnorm 来自 dh_softmax、乘法映射来自 mm4 T2D3，均重组为配置驱动的统一实现
  （`layers/softmax.py`、`layers/rmsnorm.py`、`layers/linear.py`），未搬运无关脚本。

## 四、主函数总配置（`config.py`）

- [x] 主函数 `main_config()` 已实现：层替换开关（线性/注意力/softmax/rmsnorm 乘法）+ 算子参数（D 列表、c1/c2 长度）+ 根号两模式 + silu 开关，`summary()` 可打印全配置。
- [x] 参数集中：指数参数（D 列表；长度 2 时 c1、c2 的长度）、除法参数、根号参数（同指数参数部分）、
  根号两种缩放模式选择。✅ 回填校验完成（tests/test_config.py 7 项：参数确实驱动 LUT/系数表/算子输出；
  顺带补上 MulConfig 的 D 列表校验缺口），并明确 c1_len/c2_len 仅在小于段内位宽时生效（LOD 截断）。
- [x] **silu** 实现，并包含乘法是否替换的开关。✅ `silu.py`（分支避免指数上溢；replace_mul 开关控制内部乘法是否 SNN 化）
  + `tables.py`（按配置拟合并缓存系数表，统一调度 exp_value/div_value/sqrt_value）。tests/test_silu.py 4 项全过。

## 五、验证

- [x] 单元测试：乘法 D 列表 vs 旧 (T,D)（test_multiply 7 项）；指数两模式误差（test_exp 5 项）；
  除法/根号对照 fp16_function_workspace 基准（test_sqrt_recip 8 项误差界 + 拟合 <5e-4 已对照）。
- [x] 拟合产物（系数表）由 fitting.py 可复现。✅ tests/test_config.py::test_fitting_reproducible
- [x] torch 向量化与标量路径逐位一致。✅ tests/test_torch_ops.py 6 项（乘法映射/移位加法/指数/倒数/根号）

---

## 六、GPU 映射版 + 模型替换 + 汇总测评（2026-12-14 新增）

- [x] **GPU 映射版算子**（`snn_ops/gpu_map.py`，类比 mm4 `maping_gpu` / `gpu_softmax`）：
  设备端只做位抽取 + 表 gather + 位拼装。乘法 = 1024 项同构性表（mm3 同款位技巧）；
  exp/div/sqrt = 输入 FP16 位模式 → 输出值的 65536 项全映射表（256KB/算子/配置，
  由 torch_ops 参考逐项生成 ⇒ 构建即逐位一致）。tests/test_gpu_map.py 全量位模式回归，
  CPU 实测 exp 25×+ 提速，CUDA 语义相同（无 GPU 环境自动跳过）。
- [x] **模型替换**（`layers/model_replace.py::replace_model`，参考 mm4 convert_softmax/
  convert_qwen + nonlinearity ModuleOptions）：scope=softmax/norm/mul/both 组合：
  - `layers/softmax.py::replace_softmax`：TorchFunctionMode 拦截 eager 全部显式 softmax
    （torch.softmax / Tensor.softmax / F.softmax，含 nn.Softmax 模块）；
  - `layers/norm.py`：`sn_layernorm` + `replace_layernorm`（torch.nn.LayerNorm，近似
    根号+倒数+乘法开关）；RMSNorm 走原有 replace_rmsnorm；
  - 乘法走原有 replace_linear_mul + replace_attention_mul。
  tests/test_model_replace.py 4 项（替换生效/恢复、scope 隔离、nn.Softmax 拦截、layernorm 精度）。
  顺带修复：torch.nn.RMSNorm 的 eps 可为 None（按 0 处理）；replace_rmsnorm 恢复回调容错。
- [x] **汇总测评**（`eval/run_eval.py`，一条命令多数据集）：`python3 -m eval.run_eval --suite all`。
  - GLUE 7 任务（SST-2/QQP/MNLI-m/QNLI/RTE/MRPC/STS-B，textattack bert 系，指标自包含）；
  - MMLU（cais/mmlu 全学科，Qwen 系默认 Qwen/Qwen2-0.5B，5-shot 选项 loglikelihood）；
  - case 消融：base / softmax / norm / mul / snn；profile：default / 3333 / 4444；
  - `--smoke` 离线合成小模型全链路冒烟（不下载）；数据兼容层移植自 mm4/testfull。

---

- 2026-12-15（用户反馈修正 + map 表缓存 + 对比图）：
  ① **FP16 输出范围修正**：div/sqrt 参考输出此前可超 FP16 范围（如 1/3.6e-6 ≈ 2.7e5，
  不能存 FP16 位模式）→ `f16_round_half_up` 改为**上限饱和 ±65504**（含舍入进位溢出），
  次正规域按 2^-24 网格四舍五入；torch_ops 镜像同步。输出恒为 FP16 可表示数。
  ② **map 表落盘缓存**（`snn_ops/gpu_map.py`）：全映射表存 **FP16 位模式（uint16 .npy）**，
  `snn_ops/gpu_tables/`（128KB/算子/配置，.gitignore 已覆盖）；每次运行先查表 load，
  无表才建表保存（`set_table_dir` 可换目录）。
  ③ **对比图**（`analysis/plot_operator_curves.py`，每算子一张 5 线：真值 + 2222/3333/4444/6666，
  缩放域全 FP16 输入）：`analysis/out/curve_{exp,div,sqrt}.png`。

## 七、拟合目标 RMS 选项 + 测评扩展（2026-12-15）

- [x] **fitting 双目标**（`objective="max"|"rms"`，默认 max 保持旧行为）：rms = 最小化均方根误差，
  c0 候选 = -mean 的 FP16 邻域 + minimax 解；max/rms 均以另一指标平局裁决。
  贯通 config（ApproxConfig.objective，kw_only）/ tables / torch_ops / gpu_map 表名。
  对比（`analysis/compare_objective.py`，含 nonlinearity 对照）：rms 目标 mean/rms 误差
  普遍更优（3333 1/x mean 1.75→1.47e-3、√x 8.2→7.3e-4、2^δ 1.86→1.58e-3），
  max 误差代价小（1/x +6~14%，3333 √x/2^δ 反降）；两目标均全面优于 nonlinearity。
  图：`analysis/out/objective_{3333,4444}.png` + `objective_summary.png`。
  **待用户确认**：默认目标是否切到 rms（若切需同步放宽测试误差界）。
- [x] **测评扩展**（`eval/`）：
  - 新增 MC 数据集套件（`eval/mc_datasets.py`）：arc_challenge / arc_easy / winogrande /
    hellaswag / piqa + mmlu，lm-eval 惯例 prompt + 选项 loglikelihood 打分（单 token 快速路径，
    arc/hellaswag 同时报告 acc_norm）；datasets 5.x hub 名兼容；smoke 合成示例；
  - `eval/run_eval.py` 重写：**模型列表（--models，模型名或本地路径）× 数据集列表（--datasets）
    × cases（含 all=五种全测）× 参数列表（--params，default/4 位码 d1d2t1t2）全交叉**，
    支持 llama/qwen 等任意因果 LM；GLUE 保留任务头检查点链路；
  - **CSV 增量汇总**（--csv，默认 eval/results/eval_results.csv）：每结果即时 append+flush，
    列：timestamp,model,suite,dataset,case,params,n,primary,primary_name,metrics,seconds。

---

## 八、性能优化：查表快速路径（2026-12-16）

**问题（用户反馈）**：即便 GPU 版本，模型推理效率仍太低、显存占用大。
定位：层替换（softmax/rmsnorm/silu/线性映射）全部走 torch_ops 的 float64
逐元素长链（exp/div/sqrt 每调用 ~30+ 核、含 frexp/ldexp，多个整张量临时量），
大张量上又慢又吃显存；gpu_map 的查表版未接入层路径。

- [x] **`snn_ops/fast_ops.py`（表驱动快速算子）**：重链离线折叠进查找表，运行时 1 次 gather：
  - exp：输入 clamp→FP16 截断后为纯函数 ⇒ 65536 项全映射表（复用 gpu_map 建表/落盘缓存）；
  - div：(key, frexp 指数 e) 二维表（系数模式 key=m_bits 低 10 位+特殊行；查表模式 key=addr+2^d1·[carry==1]）；
  - sqrt：(y_bits&0x7FFF, k) 二维表（全模式通用；全 FP16 位模式扫描建表覆盖 nan 载荷 key）；
  - 表值全部由 torch_ops 参考在构造输入上生成 ⇒ **与 torch_ops/标量参考逐位一致**
    （含 NaN/inf/次正规/溢出/负数等极端输入；scale 越界 clamp 与饱和语义一致）。
- [x] **层路径接入**（layers/）：softmax/rmsnorm/silu/norm/linear 全部改走 fast_ops；
  FP16 值张量（exp/div/映射输出）改 float16 紧凑存储（转换无损）；乘法按操作数精度
  自动选 float32（≤11 位有效时无损）/float64；silu 两支共用一次 exp/一次 div
  （x≥0 的 e^-x 与 x<0 的 e^x 输入同为 -|x|·log2e，融合后逐位一致）。
  **输出与旧 float64 链逐位一致**（tests/test_fast_ops.py 层路径新旧对照 4 种 dtype 全过）。
- [x] `torch_ops._mapped_bits` / `gpu_map.mul_map_value` clamp 顺序改为先转 FP16 再 clamp
  （与先 clamp 语义逐位等价），支持 bf16 等原生 dtype 操作数免 float64 中转。
- [x] **基准**（analysis/bench_speed.py，CPU torch 2.15，A/B 交替计时）：
  softmax [2,8,256,256] bf16 **4.0×/内存 3.6×**；silu [4,512,1024] **7.4×/5.8×**；
  rmsnorm 1.1×/1.5×（热点是固有 T2D3 映射）；线性映射 1.0×/1.4×。
  GPU 预期收益更大（旧链 float64 运算在 GPU 为 1/32 速率、内核数多）。
- 测试：全套无回归（含新增 test_fast_ops.py：全量 65536 位模式 × 10 配置 + 极端值 +
  层路径逐位对照 + 速度抽查）。

**下一步/可选**：① 真机 GPU 端到端评测（eval/run_eval）验证墙钟与显存峰值；
② torch.compile 融合 _mapped_bits/乘积链（当前热点是固有 T2D3 映射 ~10 个逐元素核）；
③ 可选 fast-math 模式（softmax 的 y/delta 也降到 float32，代价是 FP16 平局处偶发 1 ULP 差异）。

---

## 八、测评效率 / 显存优化（2026-12-16）

- [x] **批量 MC 打分**（`eval/run_eval.py::score_examples`）：全部 (示例,选项) 行按长度排序
  分批，左 padding + attention_mask + position_ids（cumsum 对齐 RoPE）；
  **logits_to_keep = 最长续写+1**（首个续写 token 的预测 logit 在其前一位置——
  注意 logits_to_keep=N 保留末尾 N 个位置，直接 N=续写长会错位一格），
  logits 大张量 [B,S,V] 从整序列降为续写段；`--batch-rows`（默认 16）可调。
  与逐条参考数值一致（批形状 GEMM 浮点噪声 ~1e-6，决策不变；
  tests/test_eval_scoring.py 3 项）。
- [x] **softmax 查询分块**（`SnnFullConfig.softmax_query_chunk`，默认 512，0=关）：
  注意力矩阵按查询行分块，峰值中间量 [..,S,S]→[..,chunk,S]（长序列显存大头），
  各查询行独立 → **分块与整算逐位一致**（chunk=1/7/0 测试）。
- [x] 杂项：数据集间 `torch.cuda.empty_cache()`；`analysis/bench_eval.py` 基准脚本。
- **待办**：KV-cache 前缀共享打分（prompt 不重复前向）可再提速，暂未做。

---

### 进度日志

- 2026-12-11：完成现状调研（两仓库核心实现梳理完毕），建立本 TODO 与仓库骨架。
- 2026-12-11：**阶段1完成**：`snn_ops` 骨架（bitutils/multiply/config）+ 泛化乘法 D 列表；
  tests/test_multiply.py 7 项全过（编码/解码/LUT 与原 mm4 `_encode_t_sep`/`_build_t2d3_lut` 逐位一致）。
- **发现（原实现固有特性）**：LUT 在 2^-7 尺度（指数域 8）构建，剩余位第一个 1 靠后的周期会在
  LUT 尺度指数下溢丢失（全尺度编码不丢），LUT 路径与编码路径最大差约 3%（如 x=1.2548828125→1.25）；
  mm4 与 nonlinearity 原代码均如此。已提供 `build_lut(lut_scale=30)` 精确模式（无下溢，与编码路径一致）。
  **待用户确认**：生产默认保持原行为（scale=8）还是切换精确模式（scale=30）？
- **下一步**：exp.py（查表+进位 / 系数表+LOD 两模式）→ reciprocal.py → sqrt.py → fitting.py → silu → 层替换。
- 2026-12-11（阶段2）：**指数两模式 + 统一拟合完成**：`exp.py`（encode_exp_lut/encode_exp_coeff、
  eval_coeff_poly LOD 取位）、`fitting.py`（fit_quadratic 完整枚举）；tests/test_exp.py 5 项 +
  tests/test_fitting.py 5 项全过（查表模式与原 softmax_v1/v2 逐位一致；2^x/1/x/√x 拟合 <5e-4）。
  顺带发现原实现输出下溢语义：2^delta 低于 FP16 最小正则数冲刷为 0（已保留）。
- **用户确认（2026-12-11）**：① LUT 保持原模式（scale=8，FP16 格式下的原行为）；② LOD 取位约定正确。
- 2026-12-11（阶段3）：**除法 + 根号完成**：`reciprocal.py`（1 元素查表+进位 / 2 元素系数表+LOD）、
  `sqrt.py`（两种缩放选择 x2/x4，x4 的 D1 从指数末位读取）；tests/test_sqrt_recip.py 8 项全过，
  全套 25 测试无回归。LUT 小表量化为固有粗精度（就近格点 + 5 位表），系数模式端到端误差 <3e-3。
- **下一步**：silu.py → 层替换（softmax/rmsnorm/linear/attention）+ torch 向量化 → 主配置回填校验。
- 2026-12-11（阶段4）：**silu + 统一调度完成**：`tables.py`（配置→系数表缓存 + exp/div/sqrt 调度）、
  `silu.py`（x·σ(x)，replace_mul 开关）；tests/test_silu.py 4 项全过，全套 29 测试无回归。
- 2026-12-14（阶段5）：**torch 向量化 + 层替换 + 回填校验完成**：
  `snn_ops/torch_ops.py`（T2D3 映射/移位加法/指数/倒数/根号向量化，float64 与标量路径**逐位一致**，
  eval_coeff_poly 用 rest 查表向量化）；`layers/`（`softmax.py` T2D3 换底+近似指数+近似倒数、
  `rmsnorm.py` 近似根号+倒数+replace_rmsnorm 上下文、`linear.py` sn_linear/replace_linear_mul/
  sn_matmul/replace_attention_mul(TorchFunctionMode)/sn_attention，均由 SnnFullConfig 统一驱动）；
  tests/test_torch_ops.py 6 项 + tests/test_layers.py 13 项 + tests/test_config.py 7 项全过，全套 55 测试无回归。
  回填校验发现并修复：MulConfig 缺 D 列表校验；明确 c1_len/c2_len ≥ 段内位宽时不截断。
  新增测试环境：torch 2.15.0+cpu（无 torch 时 torch 测试自动跳过）。
- 2026-12-14（用户新约定）：**系数模式求值改为一阶/二阶项合并（Horner）**：
  P = C0 + t1·(C1 + C2·t2)，**只用两次乘法**（C2×t2、t1×inner）；
  c1_len/c2_len 即两次乘法各自的输入取位宽度；拟合搜索模型同步改为二阶项输入 t1·t2
  （exp.py::eval_coeff_poly、torch_ops.py::_eval_coeff_poly、fitting.py 三处一致）。
  c1_len == c2_len 时与原 t² 形式数学等价；全套 55 测试无回归，torch/标量保持逐位一致。
- 2026-12-14（精度对比）：`analysis/compare_nonlinearity.py` 同配置对比 nonlinearity(dh_softmax)：
  输出不量化时两家拟合质量**打平**（1/x 都是 3.05e-4，最大误差同在段首 t=0 的 C0 FP16 量化）；
  原对比的 2× 差距来自 nonlinearity 表值预量化 1/2048 网格（含量化 6.5e-4）。
  ⚠️ 输出写回 FP16 时 snn_full 7.2e-4 vs nl 6.5e-4（同档）——精度对比取决于输出位宽约定。
  指数查表 v1/v2 与原实现逐位一致，snn_full 系数模式 (3,7) 比查表优两个量级；误差图在 analysis/out/。
  2026-12-14 补注：求值=整数乘法+2^n 移位（无损），误差仅来自量化点：C0 FP16、m1/m2 整数码、
  t1/t2 截取、输出舍入；"全精度"说法更正为"求值链路无额外舍入"。
- 2026-12-14（输出约定）：**用户确认输出均为 FP16** → 补齐小数末位四舍五入（half-up）+ 进位传播：
  `bitutils.f16_round_half_up`；exp 尾数域舍入改 half-up 并补**舍入进位到指数位**（原 field
  `& 0x3FF` 回绕隐患）；reciprocal/sqrt（含 torch_ops）输出全部舍入 FP16。全套 57 测试通过。
  FP16 输出后与 nonlinearity **同档**（1/x: 7.2e-4 vs 6.5e-4；√x: 5.8e-4 vs 6.0e-4）；
  系数全取 3（t1=t2=3,d1=3,d2=3，analysis/compare_all3.py 复用对方流水线同配置对比）：
  1/x 5.4e-3 vs 8.8e-3、√x 3.5e-3 vs 5.8e-3——小位宽下 snn_full 反超 ~1.6×
  （参数量化主导，拟合质量差异显现：最优 2^n 缩放 + 全枚举 vs 固定 d2+10 缩放）；
  且发现 x2/x4 两模式输出 FP16 后几乎总是落在同一格点（仅半 ULP 边界分歧）。
- 2026-12-14（乘法一致性 + 精度对比 3333/4444）：
  `analysis/verify_vs_mm3.py` 对照 **mm3 仓库**（`gush_core` 真实路径 gushneuron/gushneuron_map +
  `softmax/mm3_multiply.py`，11 组 (t,d)）：编码解码标量 / LUT / 映射全量位模式 / 乘法 direct+map
  **全部逐位一致**；仅 FP16 边缘语义差异（已分类）：① 次正规输入 snn_full 冲刷 0（与双方标量路径
  一致），mm3 map 遗留指数位；② 映射值 ≥2^16（输入指数域 30）snn_full 饱和 65504，mm3 map 回绕 inf。
  `analysis/compare_params.py` 同配置对比 nonlinearity，参数 (d1,d2,t1,t2)=3333 与 4444：
  1/x 5.4e-3 vs 8.8e-3（3333）、2.0e-3 vs 2.2e-3（4444）；√x 3.5e-3 vs 5.8e-3 / 1.3e-3 vs 2.0e-3；
  2^δ 系数模式 6.2e-3/3.7e-3 vs 查表 9.7e-2——小位宽下 snn_full 全面占优，4444 全面优于 3333。
  误差图 `analysis/out/params_{3333,4444}_error.png` + `params_compare.png`。
  补充：`analysis/verify_mul_vs_mm4.py` 另对照 nonlinearity 的 `_t2d3.py` 副本（65536 全位型
  ×(3,3)/(3,3,3)/(2,2)），结论与上条一致（含边界分类与 encode→decode 直接参考仲裁）。
- 2026-12-14（阶段6）：**GPU 映射版 + 模型替换 + 汇总测评完成**（详见「六」小节）；
  全套测试（含新增 test_gpu_map / test_model_replace）无回归。
- **下一步**：真模型端到端评测（GLUE/MMLU 链路已在 eval/run_eval 就绪，待跑全量数据）、README/文档完善。
- 2026-12-15（拟合目标 + 测评扩展）：详见「七」小节；待用户确认默认目标切换。
- 2026-12-16（性能优化）：详见「八」小节——fast_ops 查表快速路径接入层路径，
  与旧 float64 链逐位一致，CPU 实测 softmax 4×/silu 7.4×、内存 3.6~5.8×。
- 2026-12-16（测评去重）：`eval/run_eval.py` 改进——① base 不随参数组合重复
  （每模型×数据集只测一次，CSV params 记 "-"）；② 始终维护同一 CSV 文件，
  启动时读取已有结果，同配置（判重键 model×suite×dataset×case×params，base 忽略
  params，兼容历史行）自动跳过不重测，支持中断续跑；tests/test_run_eval_csv.py 5 项。
