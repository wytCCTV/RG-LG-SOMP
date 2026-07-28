# Stage 3 证据索引与状态（RG-LG-SOMP 主线）

整理日期：2026-07-26。本目录汇集 Stage 3（RD/动态路由主线，03 手册 §0 第 ⑤-⑦ 步、
§11/§13、route.md §7.2）的全部产物；此前它们散落在 `Stage_Output/Stage_two/` 下，
现按"预检 → 标定 → 正式 E1 → 规模扫描"迁入本目录，目录名逐一不变。
最新执行状态与裁决仍以工作区根目录 `route.md`（§4 进度表）为准。

## 1. 当前状态一句话

**Stage 3 主体工作全部执行完毕。v6 E1@816 两次 FAIL 冻结。2026-07-26 深夜
完成 03 §11.2 双预注册修订：v7（跨规模精度口径锚定）E1@G=1632 **八子门
全过 PASS**——规模条件主张正式成立；v8（G=816 升级语义修订：boundary
降级审计+状态继承乘子解耦）E1@G=816 **FAIL 定格但 7/8 门过**——gate1
候选比 0.369→0.212 修复、升级率 53.9%→11.3%，唯 gate2=0.687>0.60，
根因=local 帧安全开销地板+人群选择效应，诊断循环配额明确不使用。
论文三主张证据链闭合。**

## 2. 目录结构

```
Stage_three/
├── README.md                  ← 本文件
├── prechecks/                 ← Stage 3 预检/标定/规模扫描
│   ├── h2_precheck_20260726_v6_core_final/           H2 可行性网格（权威）
│   ├── stage3_h2_feasibility_decision.md             H2 裁决：Gram 候选 0.50771 过、no-Gram 0.65584 败
│   ├── stage3_offgrid_track_20260726T122151661405Z/  off-grid 双 oracle 轨道（权威）
│   ├── stage3_fixedrd_counterexample_20260726T122155621889Z/  Fixed-RD 失锁反例（权威）
│   ├── stage3_tau_calibration_20260726T132323687213Z/         tau 标定（权威）
│   ├── stage3_router_rescue_h1h4_20260726T132351755789Z/      救回 + H1/H4 预检（权威）
│   ├── stage3_e5_scale_sweep_20260726T140952730737Z/          E5 规模扫描
│   └── （其余同名早期时间戳目录为被取代的首跑，按纪律保留不引用）
└── runs/
    ├── e1_20260726T134132332697Z/   正式 E1 首跑（FAIL，4/6 门过）
    └── e1_20260726T134908229204Z/   诊断循环后重跑（FAIL，4/6 门过）
```

## 3. 权威证据链（按执行顺序）

| 步骤 | 权威产物 | 结论 |
|---|---|---|
| H2 可行性预检 | `prechecks/h2_precheck_20260726_v6_core_final/` + `stage3_h2_feasibility_decision.md` | (radius,stride,R_force,expanded)=(4,15,16,12) fit-Gram 时延比 **0.50771 ≤ 0.60** 过；no-Gram 0.65584 败；周期累计原子比 0.16360 |
| off-grid 双 oracle 轨道（route.md §7.2 第 1-4 项） | `prechecks/stage3_offgrid_track_20260726T122151661405Z/` | off-grid 误差几乎全部为 basis mismatch（中位 ≈6.7 dB），search gap ≈0；硬容差 recall 0.92/0.94；off-grid 健康门槛**尚未冻结**，须 calibration 独立标定 |
| Fixed-RD 失锁反例（03 §29 第 4 项） | `prechecks/stage3_fixedrd_counterexample_20260726T122155621889Z/` | 跳变后 Fixed-RD 跳变径命中率归零、中位 NMSE −10.8 vs Full −24.0 dB；"支持游走"每帧最多 radius/q=1 sample |
| tau 标定（03 §11，唯一写 mvp.yaml 者） | `prechecks/stage3_tau_calibration_20260726T132323687213Z/` | **tau_monitor=1.324716（q0.95，FAR 语义）、tau_scout=1.5（标定集不可辨识，取最保守）**；FAR 0.00%、事件召回 87.5%、期望候选比 0.507；已写入 `uwa-rg-lg-somp/configs/mvp.yaml` |
| 救回 + H1/H4 预检（03 §29 第 5 项） | `prechecks/stage3_router_rescue_h1h4_20260726T132351755789Z/` | 救回 5/5、跳后 recall 0.994；H4 灾难 0.86% ≤2% 过、事件召回 87.5% 过；**H1 预检口径 0.388>0.35 记为风险项**（短轨道结构性抬高，不调阈值） |
| 正式 E1（1000 帧 off-grid 主轨，03 §13.4 六门） | `runs/e1_20260726T134132332697Z/`、`runs/e1_20260726T134908229204Z/` | 两次均 **FAIL**：gate3 Δ中位 0.000 dB、gate4 灾难 1.1%/0.9%、gate5 召回 90%/100%、gate6 优于 Fixed-RD（16.9%/15.5%）全过；**gate1 候选比 0.369>0.35、gate2 时延比 1.24/1.23>0.60 两计算门未过**。重跑为 §13.4 允许的一次诊断循环（事件混合 jump/death 150/150→200/100） |
| E5 规模扫描（预注册 q 轴） | `prechecks/stage3_e5_scale_sweep_20260726T140952730737Z/` | G=q·204∈{816,1632,3264,4080}：时延比 1.05→0.86→0.79→**0.74** 单调降，候选比 0.38→**0.165**；**H1 在 G≥1632 成立；H2 的 0.60 墙钟门测试范围内未达（渐近 ~0.7）**。注意项：G=3264 层 Δ中位 1.54 dB（200 帧小样本）。**注：时延结论已被下行修正后重测取代** |
| 等价加速计时修正测量（E1 第三次运行，**不判门**） | `runs/e1_20260726T150658907076Z/`（含 measurement_note.md） | 三处实现空转修复（候选受限匹配滤波、信任只读 workspace 跳过重扫、审计列落盘），109 测试钉住；全部 5000 行结果列与权威 run **逐位一致**；gate2 1.2263→**0.9014**（v6 FAIL 不变），local 帧比值 0.869→**0.619**；升级触发首次落盘分解：boundary_hit 30.8%、状态失效 14.8%、monitor>τ 10.8%、scout 0% |
| E5 修正后重测 | `prechecks/stage3_e5_scale_sweep_20260726T150944772317Z/` | 时延比 0.924/**0.479**/**0.314**/**0.266**（G=816/1632/3264/4080），Δ 与候选比列与旧 E5 逐位一致；**0.60 门在 G≥1632 通过**，"渐近 0.74"结论被推翻；02 §11"降 40-50%"在 G≥1632 实测降 52-73%；大 G 精度警报仍待按规模重标定复核 |
| G=1632 tau 重标定+精度复核预检（含归因诊断） | `prechecks/stage3_g1632_tau_precision_20260726T154508553320Z/`（diagnosis_report.md） | §11 流程在 G=1632 标定 **FAILED**（FAR 0/30 可行）；同 RNG 流 q4↔q8 逐帧配对归因：**"精度警报"是 `Δ>3dB vs 同规模 full` 标签的规模伪影**——71 个非事件"unsafe"帧 local NMSE 逐帧不变（−23.8 dB）、full 自身改善 4.2 dB、零绝对失败；仅有 5 个绝对失败全是事件帧且 monitor 25–34 一触即发（绝对口径 FAR=0.000）；tau 不可修标签问题，方法在 G=1632 绝对精度不降反升（比 q4 full 好 2.15 dB） |
| v7/v8 设计取证（只读既有 CSV，不判门） | `prechecks/stage3_v7v8_design_forensics_20260726T170811982324Z/` | 纯锚定 per-frame 标签仍 0/30 不可行（参考自波动伪影：安静尾巴 25 帧中 11 帧 Δ_same=0）；绝对失败=唯一可探测标签（FAR=0 全网格）；conjunction 口径尺度稳健且保留 Fixed-RD 区分度；death 漏检无害证据完备；v6 FAR=0% 是 boundary 掩护效应，v8 谓词+绝对口径 q4 全网格可行 |
| **v7 标定（锚定口径，G=1632）** | `prechecks/stage3_v7_tau_calibration_20260726T171729890379Z/` | 预注册 `uwa-rg-lg-somp/docs/protocol_v7_aperture.md` 先冻结；tau_monitor=1.36504(q0.99)、tau_scout=1.5，FAR(绝对)=0、rescue 召回 0.933、E[cand]=0.183；写 `configs/v7_aperture.yaml`，mvp.yaml 不动 |
| **v7 正式 E1@G=1632 — PASS** | `runs/e1_v7_g1632_20260726T171841142565Z/`（**v7_e1_report.md**） | **八子门全过**：候选比 0.189、时延比 0.440、Δ_same 中位 0.000、Δ_anchor 中位 −1.60 dB、绝对失败 0、conjunction 灾难 1.0%（Fixed-RD 15.8%）、rescue 召回 100%、death 升级率 0（单列）。规模条件主张正式成立 |
| **v8 标定（升级语义，G=816）** | `prechecks/stage3_v8_calibration_20260726T172623050891Z/` | 预注册 `uwa-rg-lg-somp/docs/protocol_v8_escalation.md`（含运行前修订 1：state 乘子参考分布 full/local 链合并）；tau_monitor=1.426098(q0.99)、tau_scout=1.5、state_noise_multiplier=1.129133（1.10 在 healthy 合并分布拒绝 6.5%→1.0%）；写 `configs/v8_escalation.yaml` |
| **v8 正式 E1@G=816 — FAIL 定格（7/8 门过）** | `runs/e1_v8_g816_20260726T172714675174Z/`（**v8_e1_report.md**） | gate1 0.212 通过（v6 0.369 失败项修复）、升级率 53.9%→11.3%、状态失效 127→34、安全五门全过（灾难 0.7% vs Fixed-RD 15.5%、召回 87.5%）；唯 gate2=0.687>0.60，根因=local 帧安全开销地板+人群选择效应（旧 0.619 测于最易 46% 帧）+本 run 整机偏慢（分母效应）；诊断循环配额明确不使用 |
| v7/v8 报告级补算（CI/P 分位/失锁/恢复） | `prechecks/stage3_v7v8_report_supplements_20260726T181306726690Z/` | 层级 bootstrap 95% CI 全部与判决一致：v7 gate2 CI [0.419,0.466] 整体在 0.60 内、v8 gate2 CI [0.664,0.711] 整体在 0.60 外（FAIL 非噪声）；v7 gate4b CI 上界恰触 0.020（诚实注记）；连续失锁 max RG-LG 3/1 帧 vs Fixed-RD 25 帧（永久失锁）；事件恢复 0-5 帧。global/CIR NMSE、precision 需重跑，未补 |
| **v7 主张规模健康三件套（审计缺口关闭）** | `prechecks/stage3_v7_g1632_health_20260726T181533661043Z/` | ① on-grid ±1 准入（§13.4 冻结前提）@q=8：两 rho 召回 1.0 → **PASS**；② 双 oracle 分解：basis_mismatch 中位 3.05 dB（q4 的一半，与 full 改善 4.2dB 机制自洽）、search_gap≈0；③ scout(31,1)@q=8 覆盖 max 1.532<1.9375、mod-q/分数残差 χ² p=0.19/0.54 无共振。种子流后缀 50/51（全新） |
| v7/v8 偏离审计登记册（论文披露义务） | `uwa-rg-lg-somp/docs/audit_v7v8_deviation_register.md` | 5 路独立审计合并：流程未偏离（全部走预注册通道）；4 项 major 披露义务（gate4 标签载荷性、FAR 收窄、death 剔除、贡献 3 未闭合）；M4 定向扩张需降级；跨规模叙事须披露 jitter 1/q 动态难度混杂 |

## 4. 未决事项（进入下一步前）

1. **Stage 3 决策点未裁决**：收敛速度主张（02 §7/§11："时延降 40-50%"→"大字典上降约 26%"）
   还是继续工程化（batch 相关/Numba）后重测；注意 elaborate_steps.md 阶段 3 规则
   "失败只允许一次诊断循环，第二次仍失败→停主线按 02 §8 收敛"与 E1 已两次 FAIL 的关系。
2. off-grid 健康门槛（basis_mismatch_gap / search_gap）尚未在 calibration 上独立冻结。
3. E5 的 G=3264 层 Δ 中位 1.54 dB 需更大样本正式判定。
4. L=204 仍为 Blue 1 单文件 provisional 值，Blue 1-10 汇总标定与 CP 标定未做。
5. E1 通过前不下载 Black/Green、不实现 SBL/FTMSBL（route.md §7.3/§10 禁令仍生效）。

## 5. 迁移与脚本说明

- 迁移自 `Stage_two/prechecks/`（面包屑：`../Stage_two/prechecks/MOVED_TO_STAGE_THREE.md`）
  与 `Stage_two/runs/`（面包屑：`../Stage_two/runs/E1_MOVED_TO_STAGE_THREE.md`）。
- `uwa-rg-lg-somp/scripts/` 下 7 个 Stage 3 脚本
  （run_e1_mvp、run_e5_scale_sweep、calibrate_stage3_router、
  precheck_stage3_offgrid、precheck_stage3_fixedrd_counterexample、
  precheck_stage3_router_rescue_h1h4、precheck_stage3_feasibility）的输出根目录
  已同步改为 `Stage_Output/Stage_three/`；协议参数、门定义、种子逐位未动。
- `Stage_two/latest_run.json`/`latest_attempt.json` 属 Stage 2（E0），未移动。
- 03 手册与 01/02 文档为冻结文本不回写；其中引用的旧 `Stage_two` 路径以
  面包屑对应到本目录。route.md 与 `uwa-rg-lg-somp/docs/stage3_router.md`
  中的路径链接已全部更新。
