# 协议 v7 预注册:跨规模精度口径锚定(rg_lg_somp_mvp_v7_aperture)

日期:2026-07-26(深夜)。通道:03 §11.2 单因素结构修订。
本文本在任何 v7 标定/E1 运行之前冻结;运行后不回写本文件。

## 0. 定位与单因素声明

- **修订对象(唯一因素):精度口径(标签体系)。** 相对 v6 只改变
  unsafe/灾难标签的参考锚与召回口径的事件语义;路由器语义、SOMP 控制、
  导频、L=204、T=4、种子、六门结构等全部逐位继承 v6(mvp.yaml)。
- **作用域:G=1632(q=8)。** 物理邻域缩放沿用 E5/g1632 预检先例:
  `radius=q`(1 sample)、`expanded_radius=3q`、`scout_stride=31`
  (gcd(31,8)=1,3.875 samples)、`scout_offset=1`、`R_force=16`。
- **不改 v6 任何冻结判决**;v6 E1@G=816 = FAIL 定格。
- G=1632 的任何 tau 只写入本协议 run 目录与 `configs/v7_aperture.yaml`,
  **绝不写入 mvp.yaml**(now.md §6)。

## 1. 证据链(为什么是这个口径)

权威归因诊断
`Stage_Output/Stage_three/prechecks/stage3_g1632_tau_precision_20260726T154508553320Z/diagnosis_report.md`
证明 `Δ>3dB vs 同规模 full` 相对标签不具规模不变性(full 自身随 G 改善
4.2 dB 把无故障帧推爆;71 帧零绝对失败;monitor AUROC 0.623 = 无故障可探测)。

设计取证(只读既有 CSV,脚本与输出:
`Stage_Output/Stage_three/prechecks/stage3_v7v8_design_forensics_20260726T170811982324Z/`)
进一步确立:

1. **纯锚定 per-frame 标签同样不可行**:unsafe=绝对失败 OR Δ_anchor>3 在
   §11.3 冻结约束下 0/30 可行(FAR 0.28–0.37)。其安静尾巴 25 帧中 11 帧
   同规模 Δ=0.000——是 q8-full 自身对 q4-full 的逐帧波动,**升级到 full
   得到同样答案,任何路由门都不可能修复**;per-frame 单参考 Δ 标签继承
   两个参考估计器的波动方差。
2. **绝对失败是唯一"可探测性"标签**:两个尺度的全部绝对失败帧(各 5 帧)
   均为事件帧且 monitor 残差 14.6–46.3(一触即发);FAR(absolute)=0.000
   全网格。
3. **conjunction 口径(Δ_same>3 且 Δ_anchor>3)是尺度稳健的结果级灾难
   标签**:同时消除两类参考波动伪影;G=1632 探针非事件率 0.5%(门 2% 有
   4 倍裕度);对 Fixed-RD 失锁(local −10.8 vs 双参考 −24,双 Δ≈13)保持
   完全区分度;在 G=816 上 Δ_anchor≡Δ_same,自动退化为 v6 标签。
4. **death 召回语义**(now.md 遗留事项 2 的裁决):death 事件帧与事件后帧
   在两个尺度均零绝对失败、Δ_same 中位 0.000、monitor 无信号(p50≈1.1—
   1.2,max 1.32)。路径消失无需救援,漏检无害且物理上不可探测;召回
   分母排除 death,death 帧升级率单列报告。

文献先例:P2(Tarboush)RD 的 NMSE 评价以固定口径对比 Oracle-LS 下界——
跨规模精度比较使用固定锚有先例;02 §11.1 双口径同报与 fix.md"三口径
NMSE"纪律是本口径的既有文档依据。

## 2. 标签体系(冻结)

锚定参考(**测量仪器,不是参赛方法,计时不进任何门**):

- `nmse_anchor_db`:同一帧观测 `Y_all` 上,以冻结 v6 配方运行
  q=4/G=816 Full-SOMP + all-pilot refit 得到的 active-band CFR NMSE。

逐方法标签(m ∈ {Full, Fixed-RD, Periodic-RD, RG-LG, Oracle-RD}):

| 标签 | 定义 | 角色 |
|---|---|---|
| `absolute_failure_m` | `NMSE_m > −5 dB` | 二元灾难核;标定 FAR 的 unsafe 标签 |
| `delta_same_m` | `NMSE_m − NMSE_full@同规模` | 路由损失(沿 v6) |
| `delta_anchor_m` | `NMSE_m − nmse_anchor_db` | 跨规模精度锚定(新) |
| `anchored_disaster_m` | `absolute_failure_m OR (delta_same_m>3 AND delta_anchor_m>3)` | 结果级灾难标签(gate4b/gate6) |

双口径同报纪律:同规模 `Δ>3` 率、锚定 `Δ_anchor>3` 率、conjunction 率、
逐方法绝对失败率全部单列报告,任何一列不得省略。

召回口径:**rescue-relevant 事件 = jump/birth/multi**;death 帧升级率
单列报告,不进 gate5 分母。

## 3. 标定(G=1632,§11 流程镜像)

- 探针设计与 `precheck_stage3_g1632_tau_precision.py` Part A 逐位相同:
  种子 [211,223,227,229,233]、轨道混合 drift/jump/death/multi=4/2/1/1、
  16 帧、event@8、q=8 物理缩放、v6 路由语义(含 boundary 触发);每帧新增
  锚定参考计算(q4-full 于同一 `Y_all`)。
- safe 集 = 非事件 AND `delta_anchor≤0.5` AND 非绝对失败。
- 网格冻结:tau_monitor ∈ safe 集 monitor 残差分位
  {0.80,0.85,0.90,0.95,0.975,0.99};tau_scout ∈ {0.25,0.5,0.75,1.0,1.5}。
- 约束(§11.3 语义,标签按 §2):
  1. FAR = |unsafe ∩ accepted|/|unsafe| ≤ 2%,unsafe=`absolute_failure_local`;
  2. rescue 事件升级召回 ≥ 80%(death 剔除);
  3. 接受帧 `delta_anchor` 中位 ≤ 0.5 dB。
- 目标与 tie-break 冻结不变:最小化期望候选比;并列取最大 tau_scout。
- conjunction-FAR 在选中点单列报告(诊断,非约束——探针预估 8.6–14.3%,
  其不可压缩性正是 §1 第 1 条发现)。
- 选中 tau 写入 run 目录与 `configs/v7_aperture.yaml`。

## 4. E1(G=1632,1000 帧,全六门)

结构与 `run_e1_mvp.py` 逐位镜像(50 帧×2 rho×10 轨道,5 drift/2 jump/
1 birth/1 death/1 multi 每 rho,event@25,种子 [17,31,53,73,107],
SNR=15、K=4、warm-up 20,单线程 BLAS,perf_counter_ns),仅:
q=8 缩放(§0)、标定 tau 来自 `configs/v7_aperture.yaml`、每帧新增锚定
参考(计时之外)。

六门(硬判,任何一门失败即 v7 E1 FAIL):

| 门 | 定义 | 阈值 |
|---|---|---|
| 1 | RG-LG 平均候选原子比 | ≤ 0.35 |
| 2 | RG-LG/Full(同规模 q8)中位时延比 | ≤ 0.60 |
| 3a | `delta_same` 中位(RG-LG) | ≤ +0.5 dB |
| 3b | `delta_anchor` 中位(RG-LG) | ≤ +0.5 dB |
| 4a | 绝对失败率(RG-LG) | ≤ 2% |
| 4b | `anchored_disaster` 率(RG-LG) | ≤ 2% |
| 5 | rescue 事件升级召回(jump/birth/multi) | ≥ 80% |
| 6 | `anchored_disaster`(RG-LG) < `anchored_disaster`(Fixed-RD) | 严格小于 |

报告必含:双口径同报表(§2)、P90 `delta_anchor`、升级触发分解
(boundary/monitor/scout/状态失效)、death 帧升级率、逐方法
median/P95 时延与绝对失败率。

预注册预期(非门,供事后对照):gate1≈0.21(E5 重测 0.2135)、
gate2≈0.48(E5 重测 0.479)、gate4b 非事件部分≈0.5%(探针)、
gate5≈0.97(探针 0.967)。

## 5. 判定与失败处理

- 六门全过 → v7 PASS:规模条件主张(G≥1632)成立,进入 route.md 决策。
- 任一门失败 → 一次诊断循环配额(03 §13.4 语义,按 v7 独立计数);
  第二次仍失败 → v7 FAIL 定格,回到 02 §8 收敛路线。
- 失败 run 全部保留;不删除、不重跑覆盖。
- v8(升级语义修订,另立预注册)以本协议标签体系为基线,在 G=816 上
  修订升级语义;若 v7 标签体系在 E1 中暴露缺陷,v8 继承裁决影响并暂停。
