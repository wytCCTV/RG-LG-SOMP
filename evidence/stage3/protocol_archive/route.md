# RG-LG-SOMP 当前实验路线存档

归档日期：2026-07-26（深夜再更新：v7/v8 预注册修订已执行完毕）  
当前活动协议：`rg_lg_somp_mvp_v6`（G=816 基线）+ `rg_lg_somp_mvp_v7_aperture`
（G=1632 规模条件轨，**E1 PASS**）+ `rg_lg_somp_mvp_v8_escalation`
（G=816 升级语义轨，**E1 FAIL 定格，7/8 门过**）  
当前总状态：**v7 E1@G=1632 八子门全过——规模条件主张在预注册协议下正式
成立；v8 E1@G=816 七门过、唯 gate2 时延比 0.687>0.60 定格为诚实负结果
（根因=local 帧安全开销地板+人群选择效应）。v6/v5 判决不变。**  
权威规则：本文记录当前唯一有效路线；冻结的 v5/v6 结果保持原判，不因
v7/v8 口径与语义修订而回写。

> **2026-07-26 深夜 v7/v8 执行记录（03 §11.2 单因素结构修订通道）：**
> 1. **设计取证（只读既有 CSV，不跑判门实验）**：
>    [`stage3_v7v8_design_forensics_20260726T170811982324Z`](Stage_Output/Stage_three/prechecks/stage3_v7v8_design_forensics_20260726T170811982324Z/)。
>    关键发现：①纯锚定 per-frame 标签在 §11.3 冻结约束下仍 0/30 可行——安静
>    尾巴 25 帧中 11 帧同规模 Δ=0.000，是 q8-full 自身对 q4-full 的逐帧波动，
>    任何路由门不可修（per-frame 单参考 Δ 标签继承两个参考估计器的波动方差）；
>    ②两尺度全部绝对失败帧均为事件帧且 monitor 14.6–46.3（绝对口径 FAR=0.000
>    全网格）；③conjunction 口径（Δ_same>3 且 Δ_anchor>3）尺度稳健且保持对
>    Fixed-RD 失锁的区分度；④death 事件帧/事件后帧零绝对失败、Δ 中位 0、
>    monitor 无信号——召回分母剔除 death 有完备证据（now.md 遗留事项 2 裁决）；
>    ⑤v6 标定 FAR=0% 靠 boundary 硬触发掩护（其 74% 良性升级正是 H1/H2 在
>    G=816 失败的结构性原因），v8 谓词+绝对口径下 q4 全网格可行。
> 2. **v7（跨规模精度口径锚定，G=1632）**：预注册
>    [`protocol_v7_aperture.md`](uwa-rg-lg-somp/docs/protocol_v7_aperture.md)
>    先冻结后运行。标定
>    [`stage3_v7_tau_calibration_20260726T171729890379Z`](Stage_Output/Stage_three/prechecks/stage3_v7_tau_calibration_20260726T171729890379Z/)：
>    tau_monitor=1.36504(q0.99)、tau_scout=1.5，FAR(绝对)=0、rescue 召回
>    0.933、E[cand]=0.183（写入 `configs/v7_aperture.yaml`，mvp.yaml 不动）。
>    正式 E1
>    [`e1_v7_g1632_20260726T171841142565Z`](Stage_Output/Stage_three/runs/e1_v7_g1632_20260726T171841142565Z/)
>    （v7_e1_report.md）：**PASS，八子门全过**——候选比 0.189、时延比 0.440、
>    Δ_same 中位 0.000、Δ_anchor 中位 −1.60 dB、绝对失败 0、conjunction 灾难
>    1.0%（Fixed-RD 15.8%）、rescue 召回 100%、death 升级率 0（单列）。双口径
>    同报表内可见口径修订效果：同规模 >3dB 率 9.3%（旧标签伪影读数）→锚定
>    1.9%→conjunction 1.0%→绝对 0。
> 3. **v8（G=816 升级语义修订：boundary 降级审计 + 状态继承乘子解耦）**：预注册
>    [`protocol_v8_escalation.md`](uwa-rg-lg-somp/docs/protocol_v8_escalation.md)
>    先冻结后运行（含运行前修订 1：state 乘子参考分布由 full 链改为 full/local
>    链合并——smoke 暴露 router 只在 fit 行跑 SOMP、原参考分布选错；修订发生在
>    任何正式 v8 run 之前）。router 新增 `boundary_escalates` /
>    `state_noise_multiplier` 可选参数，默认=v6 行为，单测钉住逐位等价
>    （113 项 pytest 全绿）。标定
>    [`stage3_v8_calibration_20260726T172623050891Z`](Stage_Output/Stage_three/prechecks/stage3_v8_calibration_20260726T172623050891Z/)：
>    tau_monitor=1.426098(q0.99)、tau_scout=1.5、state_noise_multiplier=
>    1.129133（合并 healthy 分布 q0.99；1.10 在该分布拒绝 6.5%→1.0%）。
>    正式 E1
>    [`e1_v8_g816_20260726T172714675174Z`](Stage_Output/Stage_three/runs/e1_v8_g816_20260726T172714675174Z/)
>    （v8_e1_report.md）：**FAIL 定格，7/8 门过**——gate1 候选比 0.212 通过
>    （v6 0.369 FAIL→修复）、升级率 53.9%→11.3%、状态失效 127→34、灾难
>    0.7% vs Fixed-RD 15.5%、rescue 召回 87.5%；唯 gate2=0.687>0.60。根因
>    完备（人群选择效应：旧 0.619 地板测于最易 46% 帧；升级率压低后难帧回流
>    local，全人群 local 中位比 0.661；叠加本 run 整机偏慢的分母效应），
>    **诊断循环配额明确不使用**（无以过门为目的的合法修复路径，预注册 §4
>    预期条款生效）。

> **2026-07-26 执行与修复记录：**
> 1. 正式 v6 E0/E0b 权威 run 为
>    [`e0_20260726T101038981717Z`](Stage_Output/Stage_two/runs/e0_20260726T101038981717Z/)，
>    状态 `PASS_WITH_BOUNDARY`：核心 2 层（`SNR=15、K=4、rho={0.80,0.95}`）
>    disaster=0、oracle-gap P90≈1e-13 dB、`±1` recall=1.0，全部硬门通过；
>    边界 38 层中 25 层未达诊断门槛，按协议仅报告。同配置三次重复运行的
>    健康 CSV SHA-256 逐位一致（可复现性通过）。
> 2. **`DFT-LS-minnorm` 基线数值病态已修复。**comb-4 导频对 `L=204` 整数窗
>    是带限外推问题（数值秩 ≈ `128·204/256≈102`，奇异值谱在秩 102–116 处
>    从 1e-1 塌到 1e-12）；`np.linalg.pinv` 默认 rcond 保留塌陷方向，使该
>    基线 active-band NMSE 约 `+190 dB`（v5 报告中 `block_omp -
>    dft_ls_minnorm = -206.97 dB` 即此伪影）。现以谱隙内 `rcond=1e-2`
>    截断（秩 107/204，1e-1~1e-3 间结果差 <0.3 dB），修复后该基线
>    `SNR=15` 时为 `-13.1 dB`，重新强于 `Pilot-LS-linear`（`-2.9 dB`），
>    与 fix.md P1-1 的强弱预期一致。此为数值实现修复，协议参数与其他
>    方法逐位不变。
> 3. 历史 run `e0_...091416923767Z / ...091548588215Z / ...092031641165Z`
>    是修复前的等价验证运行（min-norm 列含上述伪影），按“失败/过程 run
>    不删除”纪律保留，不作引用。
> 4. **§7.2 第 1–4 项（off-grid 双 oracle 轨道）已完成。**新增
>    `sample_offgrid_delays / jitter_delays / ar1_gains /
>    map_delays_to_nearest_grid / match_delays_one_to_one /
>    fractional_grid_audit / local_neighborhood`（含 11 项单元测试，全套
>    100 项 pytest 通过）。权威预检
>    [`stage3_offgrid_track_20260726T122151661405Z`](Stage_Output/Stage_three/prechecks/stage3_offgrid_track_20260726T122151661405Z/offgrid_report.md)：
>    核心条件 250 个 off-grid 帧上 Full-SOMP 中位 `-23.7 dB`；
>    `basis_mismatch_gap` 中位 `≈6.7 dB` 而 `search_gap` 中位 `≈0`
>    （95/250 帧为负——SOMP 以相邻原子组合逼近连续延迟，可优于单原子
>    最近网格 oracle），即 off-grid 误差几乎全部来自字典离散化而非搜索；
>    硬容差 `1/(2q)` recall 0.92/0.94；mod-q 与分数残差均匀
>    （χ² p=0.36/0.73）；scout(15,1) 距离 max 1.870<1.875 且无 mod-q
>    共振；on-grid 20 帧双 oracle 重合到 1e-14。**off-grid 健康门槛尚未
>    冻结，仍须 calibration 独立标定。**
> 5. **03 §29 第 4 项（Fixed-RD 失锁反例）已完成。**权威运行
>    [`stage3_fixedrd_counterexample_20260726T122155621889Z`](Stage_Output/Stage_three/prechecks/stage3_fixedrd_counterexample_20260726T122155621889Z/counterexample_report.md)：
>    5 seeds×32 帧 off-grid 轨道，第 16 帧一条路径跳出局部半径后，
>    Fixed-RD 跳变径命中率归零、跳后中位 NMSE `-10.8 dB` 对 Full-SOMP
>    `-24.0 dB`；3/5 轨道 16/16 帧永久失锁。审计发现并量化了“支持游走”
>    边界机制：kmax 富余原子使支持前沿每帧最多外推 `radius/q=1` sample，
>    跳变目标距存留真径 d samples 时约需 d 帧才可能借游走复得（两条
>    d≈6.4/11.0 的轨道分别在 6/12 帧后复得），d 大于剩余帧数时永久失锁。
>    该通道依赖凑巧邻近真径、以多帧高 NMSE 为代价，不构成安全机制——
>    正是 scout/monitor/重置的动机。同日早先的三个未钉 BLAS 线程/缺审计
>    字段的预检目录被上述权威运行取代，保留不引用。

## 1. 本轮最终裁决

1. **band-exclusion 作废。**实测对标准 SOMP 的支持和 NMSE 无改善；活动代码、
   配置、测试和结果中已移除 exclusion mask、半径参数、对照脚本及诊断产物。
   后续不得把它恢复为主方法、消融项或“修复基线”的开关。
2. **主导频只保留 `1/4` 标准 comb。**在 512 个 active subcarriers 上放置
   128 个导频，signed-frequency 间隔为 4。`1/8` 不再进入合成主网格、强基线
   网格或 Stage 3。
3. **“文献没有 `1/8` 先例”不是准确表述。**Qiao 海试使用
   `86/681≈12.63%`，约为 `1/8`；FTMSBL 还给出 `32/256=1/8`。冻结 `1/4`
   的理由是三篇主线工作的可比仿真/主导频配置共同支持它，而不是否认所有
   `1/8` 先例。
4. **v5 E0 永久保留为 FAIL。**不降低 `1.5 dB` oracle-gap P90 门槛，不补跑
   有利种子，不加事后 support refinement，也不把已失败结果改称
   `PASS_WITH_BOUNDARY`。
5. **v6 采用规则矩形适用域。**Stage 3 候选核心改为
   `pilot=1/4、SNR=15 dB、K=4、rho∈{0.80,0.95}`；完整
   `SNR={0,5,10,15} × K={4,...,8}` 网格仍生成和报告，核心外 38 层全部标为
   `BOUNDARY_REPORT_ONLY`。健康阈值、SNR 定标、K 分布和噪声模型均未修改。
6. **v6 必须独立确认。**新种子固定为 `[17,31,53,73,107]`。正式 v6 E0
   尚未运行；只有新 run 的两个核心层全部通过，才可能解除 E0b 阻断。
7. **H2 仅存在一个预检候选。**`(radius, scout_stride, R_force,
   expanded_radius)=(4,15,16,12)` 的 fit-Gram 路线通过小规模 H2 预检；
   无 Gram 路线失败。H1/H4 仍未知，不能据此启动 Stage 3。

## 2. 论文证据复核

### 2.1 导频比例

| 文献 | 本地证据 | 对当前路线的含义 |
|---|---|---|
| Berger et al., 2010 | [PDF](<水声多载波稀疏信道估计基础.pdf>) 第 6 页 §V-A/Table I：`256/1024=1/4`，明确每四个子载波一个导频；第 8 页 ICI-aware 分支另加 96 个导频 | 支持基础仿真采用 `1/4`，但不能写成全篇所有分支始终只有 `1/4` |
| Qiao et al., 2019 | [PDF](<低复杂度 OMP.pdf>) 第 4 页/Table 1：仿真 `256/1024=1/4`；第 5 页/Table 3：海试 `86/681≈12.63%` | 主线复现采用仿真 `1/4`；海试值只作为约 `1/8` 的边界先例 |
| Cho & Ko, 2020 | [PDF](辅助导频驱动的自适应信道估计.pdf) 第 3、7、8 页：PPS 每四个子载波放置，即 `1/4`；另有 SPS `16/400=4%` | 支持主导频 `1/4`；SPS 必须计入总预算，不能借其额外资源提高 proposed |
| Feng et al., 2023 | [PDF](理解时间相关、MMV模型、仿真和海试评价方式.pdf) 主仿真采用 `256/1024=1/4` | 为时间相关/MMV 强基线提供相同比例的可比口径 |
| Zou et al., 2024 | [PDF](<FTMSBL 低复杂度强基线.pdf>) 给出 `32/256=1/8` | 证明 `1/8` 并非无先例；该比例不进入当前主实验 |

因此论文中的准确写法应是：

> 本文将总导频比例冻结为 `1/4`，因为它是 Berger、Qiao 仿真、Cho–Ko
> 主导频和 Feng 主仿真的共同可比配置。约 `1/8` 的配置在部分海试或其他
> 基线论文中存在，但不纳入本文主实验网格。

### 2.2 为什么不加入事后 support refinement

三篇主论文均不包含“OMP/SOMP 选完支持后再做连续延迟、Newton 或邻域替换”
这一流程：

- Berger 在固定 delay/Doppler 字典上执行 OMP；加密参数 `lambda=4` 是搜索前
  加密网格。Root-MUSIC/ESPRIT 的连续估计是独立方法，不是 OMP 后处理。
- Qiao 的 `I={1,2,8}` 是预先过采样网格；算法仍选择离散索引，最后只做一次
  LS 增益估计。
- Cho–Ko 的 LI/PCHIP 是 CFR 插值，“refined CFR”是去噪后 DFT，不是稀疏
  delay-support refinement。

本地源代码也没有可直接复用的实现：

- [当前 greedy.py](uwa-rg-lg-somp/src/rglg/estimators/greedy.py) 只执行
  最大相关选原子、append、LS 和残差停止，不移动或替换已选支持。
- [Cross-Field SOMP](Cross-Field-Channel-Estimation-for-Ultra-Massive-MIMO-THz-Systems-main/Cross-Field-Channel-Estimation-for-Ultra-Massive-MIMO-THz-Systems-main/CrossField_TWC_2024/Algorithms/SOMP.m)
  以及 near/far 两阶段版本也是固定次数的离散支持追加。
- `get_Proposed_RD_NearField.m` 只依据参考估计缩减候选字典，不精化当前支持。
- `estimate-main` 是单载波 LMS/RLS/SFTF 与 PLL；`matlab-main`、`python-main`
  是 replay/noise/unpack；它们均不能提供 OMP 支持精化。

所以现在加入 refinement 会成为看过失败 cell 后新增的算法分支，并改变 H2、
计时和 oracle 口径。若未来必须覆盖 10 dB，应另立独立协议、先补充文献依据，
再把同一个支持型 refinement 公平应用到 Full/local/所有 SOMP 变体并完整重跑；
它不能用于挽救 v5。

## 3. 当前冻结参数

活动配置见 [mvp.yaml](uwa-rg-lg-somp/configs/mvp.yaml)。

| 项目 | v6 冻结值 |
|---|---|
| 协议/schema | `rg_lg_somp_mvp_v6` / `stage2_e0_v6` |
| 正式确认种子 | `[17,31,53,73,107]` |
| OFDM | `fs=8 kHz`、`NFFT=1024`、512 active、QPSK |
| pilot | 标准 comb，唯一比例 `1/4`，`N_p=128` |
| fit/monitor | `102/26`，来自同一总导频集合 |
| CIR/字典 | `L_prelim=204`、`q=4`、`G=816` |
| SOMP | `T=4`、`Kmax=8`、噪声一致性系数 `1.10` |
| 完整生成网格 | `rho={0.80,0.95}`、`SNR={0,5,10,15}`、`K={4,...,8}`，共 40 层 |
| v6 硬核心 | `pilot=1/4、SNR=15、K=4、全部 rho`，共 2 层 |
| v6 边界 | 其余 38 层，完整报告但不参与硬 PASS |
| 健康门 | disaster `≤5%`；oracle-gap P90 `≤1.5 dB`；mean `±1` recall `≥0.90` |
| pilot 健康 | 排除小于 4 samples 的局部邻域后，all/fit far coherence 均 `≤0.40` |
| Stage 3 候选 | `radius=4`、`expanded_radius=12`、`stride=15`、`offset=1`、`R_force=16` |

v6 与 v5 相比只改变协议版本、确认种子和硬核心的最低 SNR；pilot、字典、
算法、阈值、完整网格及统计口径均保持不变。

## 4. 已完成的主线进度

| 阶段 | 当前结果 | 有效证据 |
|---|---|---|
| Gate 0 数据核验 | **PASS** | [Gate 0 报告](Stage_Output/Stage_one/runs/gate0_20260722T100816765573Z_33f05f16/gate0_verification_report.md) |
| Blue 1 单文件 L 初标 | **PASS，但 provisional** | [标定报告](Stage_Output/Stage_one/calibration/blue1_cir_window_20260726T060739092315Z/calibration_report.md) |
| Step 1 数学/物理链 | **PASS** | `scripts/verify_step1.py` |
| OMP/SOMP 基线实现 | **完成并通过单元测试** | `src/rglg/estimators/`、`tests/` |
| E0/E0b v5 | **FAIL，冻结历史判决** | [v5 报告](Stage_Output/Stage_two/runs/e0_20260726T073353749592Z/stage2_e0_report.md) |
| E0/E0b v6 | **正式 PASS_WITH_BOUNDARY（核心 2/2）** | [权威 run](Stage_Output/Stage_two/runs/e0_20260726T101038981717Z/stage2_e0_report.md)；含 min-norm rcond 修复 |
| H2 v6 小规模预检 | **Gram 候选通过；no-Gram 失败** | [H2 裁决](Stage_Output/Stage_three/prechecks/stage3_h2_feasibility_decision.md) |
| H1/H4 | **未知** | 必须由动态路由和路径事件实验确认 |
| Stage 3 前置：off-grid 双 oracle 轨道 | **完成（见文首第 4 条）** | [off-grid 预检](Stage_Output/Stage_three/prechecks/stage3_offgrid_track_20260726T122151661405Z/offgrid_report.md)；门槛待 calibration 冻结 |
| Stage 3 前置：Fixed-RD 失锁反例 | **完成（见文首第 5 条）** | [反例报告](Stage_Output/Stage_three/prechecks/stage3_fixedrd_counterexample_20260726T122155621889Z/counterexample_report.md) |
| Stage 3:RG-LG-SOMP 路由器 + tau 标定 + 救回/H1H4 预检 | **完成(2026-07-26,经 20-agent 对抗复审修正)** | [实现与标定文档](uwa-rg-lg-somp/docs/stage3_router.md);tau_monitor=1.324716(q0.95,FAR 语义)、tau_scout=1.5(标定集不可辨识,取最保守);救回 5/5、H4 灾难 0.86%、事件召回 87.5%;**H1 预检口径 0.388>0.35 为进入 E1 的风险项**(短轨道结构性抬高,不调阈值) |
| Stage 3:正式 E1 两次运行 | **FAIL(4/6 门过;精度/安全全过,计算两门未过)** | [`e1_...134132`](Stage_Output/Stage_three/runs/e1_20260726T134132332697Z/) 与诊断循环后 [`e1_...134908`](Stage_Output/Stage_three/runs/e1_20260726T134908229204Z/):Δ中位 0.000 dB、灾难率 0.9% vs Fixed-RD 15.5%、事件召回 100%;候选比 0.369>0.35、时延比 1.23>0.60。归因:G=816 小字典下门控常数开销主导(02 §8 预注册风险第 4 行) |
| Stage 3:三条预注册路线执行 | **完成(2026-07-26)** | ①共享向量化(neighborhood/boundary/集合运算,108 测试钉住等价):G=816 时延比 1.23→1.05;②[E5 规模扫描](Stage_Output/Stage_three/prechecks/stage3_e5_scale_sweep_20260726T140952730737Z/):G∈{816,1632,3264,4080} 时延比单调降 1.05→0.86→0.79→**0.74**,候选比 0.38→**0.165**(G≥1632 即过 H1 门);③规模边界结论:H1 在 G≥1632 成立;H2 的 0.60 墙钟门在测试范围内未达(渐近 ~0.7,LS/refit 常数占比),02 §11 的"时延降 40-50%"主张需按 §8 收敛(现证据支持"大字典上降 ~26%") |
| Stage 3:等价加速复查与计时修正测量 | **完成(2026-07-26 晚,经 4 路深读复查定位+109 测试钉住)** | 三处实现空转修复(候选受限匹配滤波取代无条件全 G 匹配滤波、信任只读 workspace 跳过每调用矩阵重扫、审计列落盘),全部落在共享核心(03 §8.4,Full 分母同步受益);测量 run [`e1_...150658`](Stage_Output/Stage_three/runs/e1_20260726T150658907076Z/measurement_note.md)全部 5000 行结果列与权威 run 逐位一致(纯计时修正,**不判门**,03 §13.4 诊断循环配额已用尽):gate2 1.2263→**0.9014**(仍 FAIL),local 帧比值 0.869→**0.619**;新审计列首次分解升级触发:boundary_hit 30.8%、状态失效 14.8%、monitor>τ 10.8%、scout 0% |
| Stage 3:E5 修正后重测 | **"渐近 0.74 不可达"结论被推翻:0.60 门在 G≥1632 通过** | [E5 重测](Stage_Output/Stage_three/prechecks/stage3_e5_scale_sweep_20260726T150944772317Z/):时延比 0.924/**0.479**/**0.314**/**0.266**(G=816/1632/3264/4080),Δ 中位与候选比列与旧 E5 逐位一致;02 §11 的"时延降 40-50%"在 G≥1632 实测为降 52-73%;大 G 精度警报(G=3264 Δ 1.54 dB,200 帧小样本、tau 未按规模重标定)仍在 |
| Stage 3:G=1632 tau 重标定+精度复核预检 | **§11 流程在 G=1632 标定 FAILED(0/30 可行,FAR 0.35–0.53 全挂);归因诊断完成:E5 大 G"精度警报"与标定失败同为相对标签口径伪影,非方法失效** | [预检+诊断报告](Stage_Output/Stage_three/prechecks/stage3_g1632_tau_precision_20260726T154508553320Z/diagnosis_report.md)(脚本经 3 路对抗复审,不写 mvp.yaml):同 RNG 流 q4↔q8 逐帧配对显示 71 个非事件"unsafe"帧的 local NMSE 逐帧不变(−23.81→−23.82 dB)而 full 自身改善 4.2 dB——`Δ>3dB vs 同规模 full` 标签不具规模不变性;71 帧零绝对失败,仅有的 5 个绝对失败全是事件帧且 monitor 残差 25–34 一触即发;绝对失败口径下 FAR=0.000(全网格),锚定 q4-full 口径 unsafe 率 5.92%→2.08%,q8 local 比 q4 full 好 2.15 dB;monitor 对该类"unsafe"AUROC 0.623(无故障可探测,任何 tau 不可修) |
| Stage 3 | **决策点(再更新):v6 E1@G=816 判定保持 FAIL。规模条件主张的时延+候选比证据完备(0.479/0.314/0.266);精度侧正确口径应为"绝对精度不降+相对 q=4 基线更优",同规模相对灾难标签在大 G 失义。待裁决:①v7 单因素=跨规模精度口径锚定(绝对失败+固定参考 Δ,预注册+重标定+全门重跑,03 §11.2 通道);②同时或替代:v7 单因素修 G=816 升级语义(boundary/noise 一致性)争取原规模达标** | 事件召回漏检对象(疑 death,漏检无害但须口径澄清)待逐帧核对;02 §11.1 双口径同报与 fix.md"三口径 NMSE"纪律是该口径修订的既有文档依据 |
| Stage 3:v7 跨规模精度口径锚定(2026-07-26 深夜) | **E1@G=1632 PASS,八子门全过**——候选比 0.189、时延比 0.440、绝对失败 0、conjunction 灾难 1.0%(Fixed-RD 15.8%)、rescue 召回 100%;death 语义按取证证据裁决(剔出召回分母、单列报告) | 预注册 [protocol_v7_aperture.md](uwa-rg-lg-somp/docs/protocol_v7_aperture.md);标定 `stage3_v7_tau_calibration_...171729`;正式 run [`e1_v7_g1632_...171841`](Stage_Output/Stage_three/runs/e1_v7_g1632_20260726T171841142565Z/)(v7_e1_report.md);设计取证 `stage3_v7v8_design_forensics_...170811` |
| Stage 3:v8 G=816 升级语义修订(2026-07-26 深夜) | **E1@G=816 FAIL 定格,7/8 门过**:gate1 0.212 通过(v6 0.369 失败项已修复)、升级率 53.9%→11.3%、状态失效 127→34、安全五门全过;唯 gate2=0.687>0.60,根因=local 帧安全开销地板+人群选择效应(旧 0.619 测于最易 46% 帧);诊断循环配额明确不使用 | 预注册 [protocol_v8_escalation.md](uwa-rg-lg-somp/docs/protocol_v8_escalation.md)(含运行前修订 1);标定 `stage3_v8_calibration_...172623`;正式 run [`e1_v8_g816_...172714`](Stage_Output/Stage_three/runs/e1_v8_g816_20260726T172714675174Z/)(v8_e1_report.md);router 新参数默认值=v6 行为由单测钉住 |

### 4.1 Blue 1 初步 L

`blue_1` 的官方 unpack 输出包含 2553 个时间快拍。对 `array_index=0` 的每个
快拍计算 99% 累计 CIR 能量所需前缀，再取 higher P95：

- 249 个原生 taps，原生 delay rate 为 `9765.625 Hz`；
- 换算到 8 kHz 后为 `203.9808` samples，向上取整得到 `L_prelim=204`；
- 对应窗口约 `25.4976 ms`；
- 文件存储全跨度为 `262.144` 个 8 kHz samples（`32.768 ms`），不是有效
  CIR 长度；
- 该值仅是 Blue 1 单文件初值，仍需 Blue 1–10 正式汇总；
- CP 尚未标定，不能令 `CP=L`。

### 4.2 pilot 与字典健康

- comb 间隔为 4，因此精确 delay-alias 周期为
  `1024/4=256 samples`，位于 `L=204` 窗外；
- all/fit far coherence 为 `0.127404/0.243118`，均通过 `0.40`；
- 因此 v5 唯一核心失败不能归因于远端 comb alias；
- `stratified_jittered` 和 `dealiased_quasi_comb` 只保留为通用库回归工具，
  `make_pilot_indices` 的默认及活动实验均为 `comb`。

## 5. v5 正式 E0/E0b 结果

唯一保留的正式 Stage 2 结果目录为
[`e0_20260726T073353749592Z`](Stage_Output/Stage_two/runs/e0_20260726T073353749592Z/)。
其 frozen source archive SHA-256 为
`c2a9fb4062fbe4596861bf4525b5e4d78d24f44ab5da7b3ff5ae26b84b8e3634`。

### 5.1 总判决

- 40/40 个逐 K 分层完成；
- v5 核心 3/4 通过；
- v5 边界 29/36 失败，只作报告；
- 无噪声门、配对契约、趋势、字典健康、实现一致性和图表 QA 均通过；
- 总状态：**FAIL**。

### 5.2 v5 核心四层

| rho | SNR | K | frames | disaster | mean ±1 recall | oracle-gap P90 | v5 判决 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.80 | 10 | 4 | 28 | 0 | 1.0 | 约 0 dB | PASS |
| 0.80 | 15 | 4 | 28 | 0 | 1.0 | 约 0 dB | PASS |
| 0.95 | 10 | 4 | 27 | 0 | 1.0 | **2.911754 dB** | **FAIL** |
| 0.95 | 15 | 4 | 27 | 0 | 1.0 | 约 0 dB | PASS |

机器可读入口：

- [逐 K 健康表](Stage_Output/Stage_two/runs/e0_20260726T073353749592Z/e0_baseline_health_by_path_count.csv)
- [失败摘要](Stage_Output/Stage_two/runs/e0_20260726T073353749592Z/e0_failure.json)
- [总摘要](Stage_Output/Stage_two/runs/e0_20260726T073353749592Z/e0_summary.json)
- [逐帧结果](Stage_Output/Stage_two/runs/e0_20260726T073353749592Z/e0_frame_results.csv)
- [主图](Stage_Output/Stage_two/runs/e0_20260726T073353749592Z/stage2_e0_results.pdf)

### 5.3 唯一失败层的机理

`rho=0.95、SNR=10、K=4` 的 27 帧中：

- 27 帧均迭代 4 次并以 `noise_floor` 停止；
- 23 帧 exact support recall 为 1；
- 4 帧各有且仅有一条真值被相邻一个细格替代，exact recall 为 `0.75`；
- 4 帧的 `±1` recall 仍为 1，整个 cell 的 exact recall 均值为 `26/27`；
- 这 4 帧的 gap 约为 `5.993/4.997/3.517/2.508 dB`，形成
  `P90=2.911754 dB`。

这不是相邻原子重复选取，也不是 off-grid 生成失配。band-exclusion 不会把
“选到真值相邻格”自动替换回真值；连续 refinement 在含噪情况下也不保证回到
整数真值。因此本轮选择诚实收缩适用域，而不是继续修改标准 SOMP。

## 6. v6 H2 / R_force 预检

唯一保留的预检目录为
[`h2_precheck_20260726_v6_core_final`](Stage_Output/Stage_three/prechecks/h2_precheck_20260726_v6_core_final/)。
口径为 `L=204/G=816、T=4、K=4、radius=4、stride=15、R_force=16、
expanded_radius=12、p_expand=0`，30 次预热、100 次交错计时。

| 指标 | 数值 | 裁决 |
|---|---:|---|
| Full-SOMP median | 2.37190 ms | 分母 |
| local + scout / full | 0.48381 | 组件观测 |
| 周期累计原子比 | 0.16360 | 通过 `≤0.35` 必要条件 |
| reset=full 解析时延比 | 0.51607 | H2 候选 |
| fit-Gram reset 实测时延比 | **0.50771** | **通过 `≤0.60` 预检** |
| no-Gram reset 实测时延比 | 0.65584 | FAIL |
| 最大连续非 full 帧 | 15 | 仅为周期上界 |

限制：

- `p_expand=0` 是最乐观预检，未验证 expanded 路径的真实频率和开销；
- 原子比只是 H1 的必要条件，不是动态 H1 结果；
- H4 灾难帧率完全未知；
- fit-Gram 路线不能同时宣称“无 Gram RAM”；
- 该结果不是 1000 帧正式 E1 的 median/P95/P99 声明。

## 7. 后续唯一主线

### 7.1 下一步：正式 v6 E0/E0b（**已于 2026-07-26 完成并通过**，见文首执行记录；以下为当时的预注册要求，保留存档）

1. 使用当前 [mvp.yaml](uwa-rg-lg-somp/configs/mvp.yaml) 和新种子完整运行
   40 个逐 K 分层。
2. 硬判只读取两个预注册核心层：
   `SNR=15、K=4、rho={0.80,0.95}`。
3. 两层都必须同时满足 disaster、oracle-gap P90、`±1` recall 和 far
   coherence 门。
4. 边界 38 层必须完整保留；边界失败不参与硬 PASS，也不得从论文删除。
5. 任一核心失败即停止；不实现 RD，不调 `tau_monitor/tau_scout`。

v6 的 scope 是在 v5 失败后形成的保守适用域，因此必须使用新种子确认，不能
直接从 v5 已通过的两层摘取数据并宣称 v6 PASS。

### 7.2 v6 通过后才允许 Stage 3

1. 先实现独立 off-grid 生成与两个 oracle：
   - `Oracle-continuous-delay-LS`；
   - `Oracle-nearest-grid-LS`。
2. 分开报告
   `basis_mismatch_gap = grid_oracle - continuous_oracle` 与
   `search_gap = full - grid_oracle`；off-grid 门不得复用 on-grid 的
   `1.5 dB`。
3. 支持按物理 delay 一对一匹配：
   - on-grid sanity：`|tau_hat-tau_true|≤1/q`；
   - off-grid 硬指标：`≤1/(2q)` samples。
4. off-grid 延迟直接连续采样；漂移使用独立
   `Uniform[-1/q,1/q]` samples，并审计最近细格的 `mod q` 与分数残差分布。
5. `q=4` 时保持 `gcd(scout_stride,q)=1` 和非零 `scout_offset mod q`，避免
   scout 与真值抖动共振。
6. 同条件 on-grid Full-SOMP 的 `±1` recall 必须 `≥0.90`，cell 才能进入
   RD 实验。
7. 先动态验证 H1/H4，再校准 `tau_monitor/tau_scout`；H2 候选只作为初值。
8. E1 主统计只使用
   `pilot=1/4、SNR=15、K=4、全部rho` 的 1000 个连续 off-grid 帧；
   on-grid 只作独立 sanity。

### 7.3 数据纪律

- `L=204` 在 Blue 1–10 汇总前保持 provisional；
- CP 单独标定；
- 当前不下载 Black/Green，不接触 Red；
- E1 通过前不实现 SBL/FTMSBL；它们只保留为后续强基线任务；
- OOD 揭封后不得调参。

## 8. 保留的主线证据

当前 `Stage_Output` 只保留：

- `Stage_one/runs/gate0_20260722T100816765573Z_33f05f16/`；
- `Stage_one/calibration/blue1_cir_window_20260726T060739092315Z/`；
- `Stage_two/runs/e0_20260726T073353749592Z/`；
- `Stage_three/prechecks/h2_precheck_20260726_v6_core_final/`（2026-07-26 整理时自
  `Stage_two/prechecks/` 迁入）；
- `Stage_two/latest_attempt.json`；
- `Stage_three/prechecks/stage3_h2_feasibility_decision.md`（同上迁入）。

> **2026-07-26 目录整理说明：**Stage 3 全部产物（`stage3_*` 预检、
> `h2_precheck_20260726_v6_core_final`、两次 E1 run）已从
> `Stage_Output/Stage_two/` 迁入 `Stage_Output/Stage_three/`
> （`prechecks/` 与 `runs/` 子目录），索引见
> [Stage_three/README.md](Stage_Output/Stage_three/README.md)；
> 03 手册 §11.2 所写的旧路径以 `Stage_two/prechecks/MOVED_TO_STAGE_THREE.md`
> 面包屑保持可追溯。stage3 各脚本的输出根目录已同步改写为 `Stage_three`。

用户原始 [fix.md](fix.md) 保留原样，作为问题输入记录；其历史数值不再充当
活动协议结论。

## 9. 已删除的非主线内容

已删除：

- band-exclusion 对照脚本、diagnostics 和全部相关运行结果；
- 旧 v2/v3/v4、被取代的 v5 E0 运行及所有 smoke 产物；
- Stage 2 supplementary visualizations 与其渲染脚本；
- 尚未获准开展的 Stage 3/Stage 4 输出；
- 四组旧 v4/interleaved H2 预检及被 v6 取代的 v5 H2 预检；
- legacy Score/SBL `experiment_spec.yaml`；
- 旧 `stage3_entry_decision.md` 和断链的 `fix_verification.md`；
- 两个误创建的文件 `git push -u origin main`、`h -u origin main`；
- 临时论文提取目录、测试/ruff/Python 缓存。

这些删除发生在工作区中。Git 已跟踪的代码可从版本历史恢复；未跟踪的生成结果
和临时文件不保证可恢复。

## 10. 明确禁止

- 不恢复 band-exclusion；
- 不把 `1/8` 放回活动网格；
- 不为过 Gate 修改 SNR 定标、K 分布、噪声模型或健康阈值；
- 不把 v5 改称 PASS；
- 不加入无文献预注册的事后 support refinement；
- v6 正式 E0/E0b 通过前不实现或调试 RD 门控；
- 不开始调 `tau_monitor/tau_scout`；
- 不开始 SBL/FTMSBL；
- 不下载 Black/Green，不接触 Red；
- 不把 Gram 时延和 no-Gram 内存拼接成同一个卖点。

## 11. 最终验证与复现

本轮代码验证：

- 89 项 pytest：PASS；
- Ruff：PASS；
- Step 1 数学/物理链：PASS；
- v6 smoke 执行链：`PASS_WITH_BOUNDARY`，核心健康因样本不足明确
  `SKIPPED_INSUFFICIENT_SAMPLE`；smoke 产物随后删除，未作为正式证据；
- v5 主图已目视检查，无裁切或布局错误。

PowerShell 复现命令（**不要用 `conda run`**：本机 conda 4.8.2 的
`conda run` 会缓冲全部输出直到进程结束才回显，并且不透传子进程退出码
——实测 `sys.exit(3)` 经它返回 0。据此“Gate 失败返回非零状态”的约定在
`conda run` 下不成立，必须直接调用环境内的 python）：

```powershell
cd C:\Users\shuaijie\OneDrive\桌面\channel_estimation_analysis\uwa-rg-lg-somp
D:\miniconda\envs\uwa\python.exe -B -m pytest -p no:cacheprovider -q
D:\miniconda\envs\uwa\Scripts\ruff.exe check --no-cache .
D:\miniconda\envs\uwa\python.exe -B scripts\verify_step1.py
```

下一项正式实验：

```powershell
D:\miniconda\envs\uwa\python.exe -B scripts\run_e0.py
```

正式命令若 Gate 失败会返回非零状态，但仍会保存隔离证据包；不得因此删除失败
run。只有正式 v6 E0/E0b 的两个核心层全部通过后，本文档才允许更新为
“Stage 3 可开工”。
