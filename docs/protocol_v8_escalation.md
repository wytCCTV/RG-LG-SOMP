# 协议 v8 预注册:G=816 升级语义修订(rg_lg_somp_mvp_v8_escalation)

日期:2026-07-26(深夜)。通道:03 §11.2 单因素结构修订(顺序第二步,
基线为 v7 标签体系,见 `protocol_v7_aperture.md`)。
本文本在任何 v8 标定/E1 运行之前冻结;运行后不回写本文件。

## 0. 定位与单因素声明

- **修订对象(唯一因素,相对 v7):升级语义。** 标签体系逐位继承 v7
  (在 G=816 上 `delta_anchor ≡ delta_same`,锚即同规模 full,v7 标签
  自动退化为 v6 兼容形态);SOMP 控制、导频、L、T、种子等继承 v6。
- **作用域:G=816(q=4,原规模)**,目标是争取原规模全门达标。
- 升级语义修订包含两个**已审计**子通道(一揽子,同属"何时升级/何时
  继承状态"这一个语义因素):
  1. **boundary 触发降级为审计字段**:`boundary_hit` 不再进入 unsafe
     谓词(仍逐帧落盘)。unsafe = `~isfinite(r) | r>tau_monitor |
     scout_hit | cond>max`。
  2. **状态继承噪声一致性乘子解耦**:all-pilot refit 的状态继承检查改用
     独立乘子 `state_noise_multiplier`(由标定集冻结),SOMP 停止乘子
     1.10 保持不变。
- **不改 v6/v7 任何冻结判决。** tau 与新常数写入 run 目录与
  `configs/v8_escalation.yaml`,不写 mvp.yaml。

## 1. 证据链(为什么改这两处)

计时修正测量 run `e1_20260726T150658907076Z`(5000 行审计列)与设计
取证(`stage3_v7v8_design_forensics_20260726T170811982324Z/`):

1. **升级率 53.9% 的构成**:full 帧 265 = 首帧 20 + **状态失效强制 145**
   + R_force 5 + 升级终点 95;升级帧 369 中 **boundary-only 273(74%)**、
   monitor 90、scout 0。
2. **boundary-only 升级全部良性**:273 帧 Δ_same p50=0.000、p90=0.96、
   max=3.87,**零绝对失败**,事件占比 1.1%。boundary 的设计动机(路径
   漂出窗口)在逐帧重心化下不可能发生(漂移 ≤1/q sample/帧 « radius
   1 sample);真正的跳变/新生路径由 monitor 捕获(事件帧 monitor
   14.6–46.3)。
3. **boundary 的真实历史作用是掩护 FAR 约束**:q4 标定在 v6 谓词下
   FAR=0%,去掉 boundary 后按 v6 标签 FAR=3.0–15.2%(全部超 2% 门)——
   即 v6 的 FAR=0 靠硬触发把 74% 良性帧升级换来,这正是 H1/H2 计算门
   在 G=816 失败的结构性原因。**在 v7 绝对口径下,q4 无 boundary 谓词
   FAR=0.000 全网格**、rescue 召回 0.933–0.967、E[cand] 最低 0.152、
   探针升级率 4.5–29.4%(对比 v6 实测 53.9%)。
4. **状态失效通道是乘子口径错配**:`final_noise_consistent=False` 148 帧
   (14.8%)零绝对失败(Δ p50=1.11),但清空支持引发 145 次次帧强制
   full。1.10 是 SOMP 停止的噪声一致性乘子,而 all-pilot refit 残差含
   off-grid 基失配泄漏地板,二者语义不同,应分别标定。

## 2. 语义定义(冻结)

router 变更(`rglg.estimators.router`,新增 RouterConfig 可选字段,
**默认值 = v6 行为,由单元测试钉住逐位等价**):

- `boundary_escalates: bool = True`;v8 置 False:`boundary_hit` 仅审计。
  扩张中心构造中的"被选中边界原子"项随之不再注入(该项只在
  boundary 触发的扩张中非空);其余扩张逻辑不变。
- `state_noise_multiplier: float | None = None`;None ⇒ 沿用
  `somp_controls["noise_residual_multiplier"]`(v6);v8 置为标定值:
  状态继承检查 `E_refit ≤ state_noise_multiplier · N_p·T·σ̂²`。
  SOMP 停止阈值与 `final_noise_consistent` 审计列的**落盘口径不变**
  (审计列仍按 1.10 报告,便于跨协议对比;状态继承另用新判据,
  新增审计列 `state_inherit_ok`)。

`state_noise_multiplier` 标定规则(冻结,**运行前修订 1**):标定探针上
healthy 帧(非事件、非绝对失败)的 all-pilot refit 残差比
`E_refit/(N_p·T·σ̂²)`,**合并 full 链与 local 链两个分布**后取
**q0.99 分位**,四舍五入到 1e-6。

> **修订 1 记录(2026-07-26,首次 smoke 后、任何正式 v8 run 之前):**
> 原文写"Full-SOMP all-pilot refit 残差比"。smoke 显示该分布 q0.99≈1.098
> (healthy 拒绝率 0%),与 E1 实测 14.8% 状态失效矛盾。根因:router 按
> 设计只在 fit 行(102)上运行 SOMP(monitor 独立性),其支持的 all-pilot
> refit 残差系统性高于全导频 SOMP 支持;原规则选错了参考分布。修订为
> 合并探针 full 链(fit=全导频 SOMP)与 local 链(fit 行 SOMP,即 router
> 实际路径)的 healthy refit 残差比后取 q0.99——覆盖 router 的两种模式。
> 本修订发生在正式标定/E1 之前,不构成看结果改协议。

## 3. 标定(G=816,§11 流程镜像 + v8 谓词)

- 探针设计与 `calibrate_stage3_router.py` 逐位相同(种子
  [211,223,227,229,233]、4/2/1/1 混合、16 帧、event@8、q=4),但:
  1. 网格评估的升级谓词为 v8 谓词(无 boundary);
  2. 每帧新增 Full-SOMP refit 残差比落盘(供 state 乘子分位);
  3. 标签与约束按 v7 体系:FAR(absolute)≤2%、rescue 召回(剔 death)
     ≥80%、接受帧 `delta_anchor` 中位 ≤0.5 dB(在 816 即 Δ_same)。
- 网格/目标/tie-break 冻结不变。
- 产物:`tau_monitor`、`tau_scout`、`state_noise_multiplier` 写入
  run 目录与 `configs/v8_escalation.yaml`;mvp.yaml 不动。
- 取证预估(非承诺):可行域 6/6,选点趋向 q0.99(E[cand] 0.152)。

## 4. E1(G=816,1000 帧,全六门)

结构与 `run_e1_mvp.py` 逐位镜像(q=4、radius=4、stride=15、offset=1、
R_force=16、种子/轨道/事件/warm-up/计时协议不变),仅:router 使用 v8
语义与 v8 标定常数;标签按 v7 体系(锚=同规模 full,`delta_anchor`
列与 `delta_same` 相等,无需另跑锚仪器)。

六门与 v7 §4 同构(在 816 上 3b≡3a、4b 的 conjunction 退化为
`abs OR Δ_same>3`):

| 门 | 定义 | 阈值 |
|---|---|---|
| 1 | RG-LG 平均候选原子比 | ≤ 0.35 |
| 2 | RG-LG/Full 中位时延比 | ≤ 0.60 |
| 3a=3b | `delta_same` 中位(RG-LG) | ≤ +0.5 dB |
| 4a | 绝对失败率(RG-LG) | ≤ 2% |
| 4b | `anchored_disaster` 率(RG-LG)(=abs OR Δ_same>3) | ≤ 2% |
| 5 | rescue 事件升级召回(jump/birth/multi) | ≥ 80% |
| 6 | `anchored_disaster`(RG-LG) < 同标签(Fixed-RD) | 严格小于 |

注:4b 在 G=816 的定义严于 v6 gate4(多含绝对失败项),不构成放宽;
v6 E1 实测该率 0.9%(相对项)+0%(绝对项),有裕度。

报告必含:升级触发分解(boundary_hit 审计率 vs 实际升级通道)、
`state_inherit_ok` 与旧判据的差异帧数、双口径同报表、death 帧升级率、
逐方法 median/P95 时延与绝对失败率。

预注册预期(非门):升级率 53.9%→~10–15%;gate1≈0.25;gate2 受
local 帧安全开销地板(0.619)制约,**通过与否不确定**——若 gate2 以
0.60–0.63 边缘失败而其余全过,该结果如实定格为"G=816 计算门残余
差距 = 方法安全开销地板",不做第二次以过门为目的的重跑。

## 5. 判定与失败处理

- 六门全过 → v8 PASS:原规模达标主张成立。
- 任一门失败 → 一次诊断循环配额(按 v8 独立计数);第二次仍失败 →
  v8 FAIL 定格,G=816 结论维持"诚实负结果 + 规模条件主张"。
- 失败 run 全部保留。router 新参数默认值必须保持 v6 行为逐位等价,
  以保证 v6 证据可复现。
