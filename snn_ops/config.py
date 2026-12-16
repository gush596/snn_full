"""主函数：所有开关与参数集中配置（用户要求"所有设置都放在一个主函数里面"）。

可直接设置：
- 是否替换某一层的乘法：整体计算（线性层、注意力层）、softmax 内、rmsnorm 内；
- 指数参数：D 列表（1 或 2 元素），长度 2 时 c1、c2 的取位长度；
- 除法参数：同指数参数结构；
- 根号参数：同指数参数结构，另有两种缩放选择
  （"x2"：都缩放到 [1,2)，上半区间乘固定 √2 = 181/128；
    "x4"：缩放到 [1,4)，获取 D1 bit 脉冲时包含指数位最后一位）；
- silu：是否替换，及其内部乘法是否替换。
"""

from dataclasses import asdict, dataclass, field, replace


@dataclass(frozen=True)
class MulConfig:
    """乘法：D 列表 [D1,...,DT]，长度即周期数（原 (T, D) → 列表）。"""
    d_list: tuple = (3, 3)          # 原 T=2、D=3 的等价写法；可只含 1 个值
    use_round: bool = True          # 末周期进位舍入

    def __post_init__(self):
        if not self.d_list or any((not isinstance(d, int)) or d < 1 for d in self.d_list):
            raise ValueError(f"乘法 D 列表必须是正整数列表，得到 {self.d_list!r}")

    @property
    def periods(self) -> int:
        return len(self.d_list)


@dataclass(frozen=True)
class ApproxConfig:
    """指数 / 除法 / 根号参数（D 列表 1 或 2 元素）。

    - 1 元素 [d1]：执行原指数查表方案，包含进位操作。
    - 2 元素 [d1, d2]：查找系数表（c0/c1/c2），类似乘法 LOD 找后面第一个 1，
      按 c1_len / c2_len 指定位宽取两次乘法的输入（一次项乘数 t1、二次项乘数 t2）；
      求值合并一阶/二阶项（Horner）：P = C0 + t1·(C1 + C2·t2)，只用两次乘法；
      d2 = 系数整数位宽（m1、m2 ∈ [0, 2^d2-1]，拟合时区间缩放到 0..2^d2-1）。
    """
    d_list: tuple = (3, 7)
    c1_len: int = 7                 # 一次项取位宽度（"c1 的长度"）
    c2_len: int = 7                 # 二次项取位宽度（"c2 的长度"）
    # 拟合目标："max" 最小化最大误差（默认）；"rms" 最小化均方根误差
    objective: str = field(default="max", kw_only=True)

    @property
    def mode(self) -> str:
        return "lut" if len(self.d_list) == 1 else "coeff"

    def __post_init__(self):
        if len(self.d_list) not in (1, 2):
            raise ValueError(f"指数/除法/根号的 D 列表只能有 1 或 2 个元素，得到 {self.d_list!r}")
        if self.objective not in ("max", "rms"):
            raise ValueError(f"objective 只能是 'max' 或 'rms'，得到 {self.objective!r}")


@dataclass(frozen=True)
class SqrtConfig(ApproxConfig):
    """根号参数：D1 从指数位末尾读取；两种缩放选择。"""
    scale_mode: str = "x4"          # "x2"：缩放 [1,2)×√2（方法二）；"x4"：[1,4) D1 含指数末位（方法一）

    def __post_init__(self):
        super().__post_init__()
        if self.scale_mode not in ("x2", "x4"):
            raise ValueError(f"根号缩放模式只能是 'x2' 或 'x4'，得到 {self.scale_mode!r}")


@dataclass(frozen=True)
class SnnFullConfig:
    """总配置：层替换开关 + 各算子参数。"""
    # ---- 是否替换某一种层的乘法 ----
    replace_linear_mul: bool = True       # 线性层乘法
    replace_attention_mul: bool = True    # 注意力层乘法
    replace_softmax_mul: bool = True      # softmax 里面的乘法
    replace_rmsnorm_mul: bool = True      # rmsnorm 的乘法
    replace_layernorm_mul: bool = True    # layernorm 的乘法
    # ---- silu ----
    replace_silu: bool = True             # 是否用 SNN 化 silu 替换
    silu_replace_mul: bool = True         # silu 内部乘法是否替换
    # ---- 显存优化 ----
    softmax_query_chunk: int = 512        # softmax 按查询行分块（限峰值显存）；0 = 不分块
    # ---- 算子参数 ----
    mul: MulConfig = field(default_factory=MulConfig)
    exp: ApproxConfig = field(default_factory=ApproxConfig)
    division: ApproxConfig = field(default_factory=ApproxConfig)
    sqrt: SqrtConfig = field(default_factory=SqrtConfig)

    def summary(self) -> str:
        lines = ["snn_full 配置:"]
        lines.append(f"  层替换: 线性乘法={self.replace_linear_mul} 注意力乘法={self.replace_attention_mul}"
                     f" softmax乘法={self.replace_softmax_mul} rmsnorm乘法={self.replace_rmsnorm_mul}"
                     f" layernorm乘法={self.replace_layernorm_mul}")
        lines.append(f"  silu: 替换={self.replace_silu} 内部乘法替换={self.silu_replace_mul}")
        if self.softmax_query_chunk:
            lines.append(f"  显存: softmax 查询分块={self.softmax_query_chunk}")
        lines.append(f"  乘法 D 列表={list(self.mul.d_list)} (T={self.mul.periods}) 进位舍入={self.mul.use_round}")
        for name, cfg in (("指数", self.exp), ("除法", self.division), ("根号", self.sqrt)):
            extra = f" 缩放={cfg.scale_mode}" if isinstance(cfg, SqrtConfig) else ""
            obj = "" if cfg.objective == "max" else f" 目标={cfg.objective}"
            lines.append(f"  {name}: D={list(cfg.d_list)} 模式={cfg.mode}"
                         f" c1_len={cfg.c1_len} c2_len={cfg.c2_len}{extra}{obj}")
        return "\n".join(lines)


def main_config(
    *,
    # 层替换开关（默认全开）
    replace_linear_mul: bool = True,
    replace_attention_mul: bool = True,
    replace_softmax_mul: bool = True,
    replace_rmsnorm_mul: bool = True,
    replace_layernorm_mul: bool = True,
    replace_silu: bool = True,
    silu_replace_mul: bool = True,
    softmax_query_chunk: int = 512,
    # 乘法：D 列表
    mul_d_list=(3, 3),
    mul_use_round: bool = True,
    # 指数参数：D 列表（1/2 元素），c1/c2 取位长度
    exp_d_list=(3, 7),
    exp_c1_len: int = 7,
    exp_c2_len: int = 7,
    # 除法参数：同指数结构
    division_d_list=(3, 7),
    division_c1_len: int = 7,
    division_c2_len: int = 7,
    # 根号参数：同指数结构 + 两种缩放选择
    sqrt_d_list=(3, 7),
    sqrt_c1_len: int = 7,
    sqrt_c2_len: int = 7,
    sqrt_scale_mode: str = "x4",
    objective: str = "max",
) -> SnnFullConfig:
    """唯一主入口：集中设置所有替换开关与算子参数。"""
    return SnnFullConfig(
        replace_linear_mul=replace_linear_mul,
        replace_attention_mul=replace_attention_mul,
        replace_softmax_mul=replace_softmax_mul,
        replace_rmsnorm_mul=replace_rmsnorm_mul,
        replace_layernorm_mul=replace_layernorm_mul,
        replace_silu=replace_silu,
        silu_replace_mul=silu_replace_mul,
        softmax_query_chunk=softmax_query_chunk,
        mul=MulConfig(tuple(mul_d_list), mul_use_round),
        exp=ApproxConfig(tuple(exp_d_list), exp_c1_len, exp_c2_len, objective=objective),
        division=ApproxConfig(tuple(division_d_list), division_c1_len, division_c2_len,
                              objective=objective),
        sqrt=SqrtConfig(tuple(sqrt_d_list), sqrt_c1_len, sqrt_c2_len, sqrt_scale_mode,
                        objective=objective),
    )
