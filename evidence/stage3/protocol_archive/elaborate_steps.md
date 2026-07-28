# RG-LG-SOMP 分阶段执行规划（阅读 × 理解 × 复现）

> **本文件作用：** 把项目拆成可执行阶段，每个阶段明确回答三件事——**读什么论文、理解什么、复现什么（及预期结果）**。
> **配套文件：** `01_优先阅读与复现论文要点.md`、`02_RG-LG-SOMP创新点与研究边界.md`、`03_RG-LG-SOMP具体实验规划与操作步骤.md`。本文件是它们的「执行视图」，冲突时以 `03` 的参数为准。
> **代码工程：** `uwa-rg-lg-somp/`（顶层包 `rglg`）。
> **生成日期：** 2026-07-19。

---

## 0. 总原则与全局纪律（每个阶段都适用）

1. **先正确、再健康、再快速、最后创新。** 顺序永远是：E0证明实现正确 → E0b证明Full-SOMP绝对健康 → 固定 RD 能加速但会失锁 → 侦察/监测识别风险 → 扩张/重置限制错误传播 → 同一 CPU 同一帧证明精度—时延收益。
2. **配对比较。** 所有方法共享同一信道、同一 payload、同一噪声、同一 pilot 位置、同一 fit/monitor 划分、同一 frame_id。主分析用逐帧配对差，不比较独立均值。
3. **冻结即不可动。** 种子、pilot split、`scout_offset`、阈值一旦冻结，所有方法共用；`test/OOD` 数据永不进入阈值标定。
4. **失败帧保留。** `finite_output=false`、`hard_fallback=true` 的帧不得被聚合脚本静默过滤。
5. **每步先 smoke。** 长任务先跑 10 帧；每条结果写入 `config_hash` + `git_commit`。
6. **门槛制。** E0实现正确性与E0b基线健康是两道独立硬门；任一道未过均不得进入Stage 3。后续每阶段也有Gate，未过只允许一次预注册诊断循环，第二次仍失败就按 `02` §8 收敛，**不恢复 SBL 后验方差 / Score 网络主线**。
7. **术语红线。** 回放结果只能写 `replay-reference NMSE` 或链路 BER/BLER，**永不**写「恢复了海洋物理真值 CIR」。

---

## 1. 论文阅读地图（总览索引）

> 原则：**不通读**。每篇只读「目标节」，提取「产物」，喂给对应工程模块。精读=逐公式；浏览=看结论。

| 优先级 | 论文 | 只读这些节 | 提取产物 | 服务阶段 | 是否复现 |
|---|---|---|---|---|---|
| P0-1 | **Berger 2010**（多载波稀疏 CE 基础） | 系统模型 `y=Ah+n`、延迟/延迟-Doppler 字典、CS 估计器（OMP/BP） | 观测模型、分数延迟字典、OMP | 阶段 1–2 | 地基（非整篇复现） |
| P0-2 | **Qiao 2019**（低复杂度 OMP） | 预计算内积、延迟 LS、相邻块跟踪、复杂度分析、海试对比 | 低复杂度 OMP、复杂度三分法 | 阶段 2 | ✅ 一致性+计时 |
| P0-3 | **Tarboush Cross-Field**（RD） | RD 构造、SOMP 流程、模型选择门控、错误传播；代码 `Algorithms/SOMP.m`、`Utilities/get_*Dictionary*.m` | RD 机制、SOMP 数值对照 | 阶段 1、3 | 读机制（参数不照搬） |
| P0-4 | **Cho & Ko 2020**（自适应去噪 CE） | 主/辅导频机制、用「未参与估计的数据误差」选参数、公平性计入 | fit/monitor 划分依据 | 阶段 3 | 迁移思想 |
| P1-1 | **Feng 2023**（TSBL/VBI-TSBL） | block SMV/MMV 模型、TSBL 与 VBI-TSBL 迭代结构、时间相关、海试 MSE/BER | 强基线 TSBL | 阶段 5 | ✅ 自实现（our impl.） |
| P1-2 | **Zou 2024**（FTMSBL） | fast marginalized likelihood、避免矩阵求逆、共同稀疏、停止条件、存储/复杂度 | 强基线 FTMSBL | 阶段 5 | ✅ 自实现（our impl.） |
| P1-3 | **Tian 2024**（鲁棒 ADMM） | `l1-l1` 目标、ADMM/APG、脉冲噪声退化对比 | 扩展基线 | 扩展阶段 | 可选 |
| 背景 | Score-Based CE（2204.07122）、量化潜变量 CE（2309.04014）、四份综述（R1–R4） | 仅写引言/相关工作时查 | 引用素材 | 阶段 8 | ❌ 不复现 |

---

## 2. 阶段详解

> 每阶段结构固定：**① 读什么 · ② 理解什么 · ③ 复现什么 + 预期结果 · Gate**。
> 「理解什么」中的字母（A–I）对应第 3 节《需自己推导的核心公式》。

### 阶段 0 — 环境与数据准备（S0，约 0.5–1 周）

- **① 读什么：** 暂不精读。快速浏览 Berger 2010 引言，建立「长时延 / 多径 / Doppler / ICI」术语；读 `uwa-channels` 官方文档与 `python-main/README`。
- **② 理解什么：**
  - UWA 信道为何长时延、显著多径、Doppler/ICI（定性）。
  - `h_hat` 是 **replay-reference**，不是物理真值。
  - 官方回放三种跟踪模式：`theta_hat`（仅相位）/ `phi_hat`（相位+延迟，`drift=phi_hat/(2πfc)`）/ 无跟踪（纯卷积）——见第 3 节 I 条。
  - 数据集域划分：`Blue`=In-Dist，`Red`=开发偏移，`Black/Green`=冻结 OOD（数据集另有 `Yellow/Purple/Pink/Brown` 可作额外 OOD）。
- **③ 复现什么 + 预期：**
  - 建环境（见附录 B）；`python -c "import numpy,scipy,h5py,uwa_channels"` 打印 `ok`。
  - 算法MVP不需要Blue下载；进入回放冒烟时才下 `blue_1.mat`+`blue_noise.mat`（合计约0.206 GB，**Zenodo 21287414**，见附录 A），跑通改成 `array_index=[0]` 的 `example_replay.py`。
  - 编写 `verify_data.py`：校验 SHA256、打印通道数/采样率/时延扩展/快拍数、随机回放画 CIR 瀑布图。
  - **预期：** 弹出三张图（波形/相关峰/PSD），相关峰在 13 kHz 附近有尖峰；打印 `h_hat` 维度 `(时间快拍, 水听器数, 抽头L)` 与 `fs_delay/fs_time/fc`；记录数据版本与哈希。
- **Gate 0：** 官方样例能无错回放；每域参数打印完整；数据哈希入库。

---

### 阶段 1 — 系统模型与字典（S1 / 工程 Step 1，约第 1 周前半）

- **① 读什么：** **Berger 2010 精读**（系统模型 + 字典两节）。**配代码读** Cross-Field 的 `Algorithms/SOMP.m`、`Utilities/get_DictionaryULA.m`（只看「延迟↔线性相位、字典列构造」的写法，⚠️ 它是角度极坐标字典，参数不照搬）。
- **② 理解什么（本阶段必推）：**
  - **A** 观测模型 `y=Ah+n` 的完整链条（OFDM 时域 → 频域导频）。
  - **B** 分数延迟字典与离网泄漏（为何 `±1` 原子容差）。
  - **D** 伴随算子与伴随测试。
  - **F** FFT 归一化约定与 SNR 定义（结合官方回放「输出不再归一化」）。
- **③ 复现什么 + 预期：**
  - `build_delay_dictionary`使用物理尺度
    `F[m,g]=exp(-j2π·k_signed[m]·τ_g/nfft)`；正交FFT下
    `H_phys=√nfft·fft_norm(h)`，不能在物理字典中再除以`√nfft`。
  - active band按signed-frequency顺序跨raw bin 0排列；协议v6中所有方法和
    `T`块共用文献式标准comb导频，总pilot比例固定为`1/4`（128/512 active
    subcarriers），相邻导频间隔4。
  - 在`q=4`下该comb的首个精确别名周期为1024个细格，即256 samples，
    位于当前`L=204`窗外；`stratified_jittered`与
    `dealiased_quasi_comb`只保留为通用代码回归，不进入活动实验路线。
  - 对all和Stage 3 fit字典，排除`|Delta tau|<4 samples`后最大远端相干均须
    `<=0.40`；不能用相邻过采样原子主导的全局mutual coherence代替此检查。
  - `L`与CP分别标定：Blue 1单文件初步值为`L=204`，等待Blue 1～10正式
    calibration；CP尚未标定，不默认等于`L`。
  - 全导频字典只归一化一次并保存`column_scales`；fit/monitor按位置切行，最终增益除以对应scale恢复物理尺度。
  - 跑`pytest`并要求全部通过；再跑`python scripts/verify_step1.py`，最后一行必须是
    `STEP 1 VERIFICATION: PASS`。
  - **预期数值：** 伴随测试`<1e-10`；DFT round-trip`<1e-12`；独立
    IFFT→CP→时域卷积→去CP→FFT链与`A@h`、`forward_ofdm`相对误差均`<1e-10`；
    unit impulse误差`<1e-12`；v6标准comb的all/fit远端相干通过`0.40`门槛；
    固定正确预测器与独立噪声的Monte Carlo monitor残差均值接近1。
- **Gate 1：** 全部算子单测通过；无噪声、真值在网格时字典能精确表示。**任一无噪声测试失败 → 停，不进入基线。**

---

### 阶段 2 — 明确命名的非稀疏基线与OMP/SOMP（S2 / 工程 Step 2，约第 1 周后半）

- **① 读什么：** **Qiao 2019 精读**（低复杂度机制那节：预计算候选签名 Hermitian 内积、把 LS 推迟到最终支持、相邻块延迟跟踪、复杂度三分法）。**Cross-Field `SOMP.m`** 作为你 SOMP 的**数值对照基准**。
- **② 理解什么（本阶段必推）：**
  - **C** SOMP 联合相关 `c_g=‖a_g^H R‖₂`（MMV 行范数聚合）。
  - **G** NMSE 的 dB 域 vs 线性域平均（Jensen 偏差）。
  - OMP停止条件族：协议v6主要使用
    `||R||² <= 1.10*N_obs*sigma²`噪声一致性停止，固定相对残差阈值关闭；
    `Kmax=8`暂时只是安全上限，另保留相对改善和LS条件数保护。
  - `oracle-support LS` 作为精度上界的意义。
- **③ 复现什么 + 预期：**
  - 同时实现并明确命名`Pilot-LS-linear`与`DFT-LS-minnorm`，再实现标准`OMP`、
    `Full-SOMP`及`Oracle-support-LS`；不得把两个非稀疏基线合称“LS”。
  - 实现「低复杂度 OMP」：标准 OMP / 预计算内积 OMP / 延迟 LS 版三者在数值容差内**输出相同支持与信道**，再比 median/P95 CPU。
  - 先跑 **E0实现正确性门**（`03` §12.2–12.3）：全pilot无信道→数值精度；
    全pilot短CIR→恢复；少pilot on-grid稀疏CIR→OMP恢复；共同支持→SOMP恢复；
    参考/优化实现一致；SNR趋势与方法间配对关系合理。活动协议只有`1/4`，
    不再设置跨pilot比例趋势门。
  - E0通过后，以新run ID跑 **E0b绝对健康门**（`03` §12.4–12.5）：
    active-band CFR为主要指标，CIR为诊断；完整网格和`K=4...8`分层同时报告
    global、逐帧median、`NMSE>-5 dB`绝对失败率、相对Oracle的CFR gap
    median/P90与`±1`support recall。
  - 每个greedy帧保存`stop_reason`、残差能量、期望噪声能量和
    `noise_normalized_residual`；检查噪声一致性停止确实生效。
- **Gate E0：** 任一无噪声/一致性测试失败 → 停；`Full-SOMP`与参考实现不一致
  → 禁止进入RD。
- **Gate E0b：** all/fit远端相干`<=0.40`；v6 Stage 3核心
  `pilot=1/4、SNR=15、K=4、全部rho`的每个分层中，Full-SOMP CFR绝对
  失败率`<=5%`、逐帧CFR oracle gap P90`<=1.5 dB`且mean `±1`support
  recall`>=0.90`。其他格子完整报告为适用边界，不参与硬PASS。
- **活动E0结构：** 总pilot仅`1/4`，全网格为
  `rho(2) × SNR(4) × K(5)=40`个K分层；其中硬准入核心2层，边界38层。
  边界必须报告但不参与硬PASS。
- **当前状态（2026-07-26）：** band-exclusion已作废且已从活动代码/结果
  移除。正式v5 E0
  `Stage_Output/Stage_two/runs/e0_20260726T073353749592Z`结果为**FAIL**：
  40/40层均已评估，核心3/4通过；唯一核心失败为
  `rho=0.95、SNR=10 dB、K=4`，其P90 oracle gap为`2.911754 dB`
  （门槛`<=1.5 dB`），同时disaster rate为0、mean `±1`recall为1.0。
  边界29/36失败；all/fit远端相干分别为`0.127404/0.243118`，均通过
  `0.40`门。Stage 3继续阻断，既定健康门槛不作修改；最终状态与证据入口
  以`route.md`为准。
  v6把`SNR=15、K=4、全部rho`预注册为规则矩形核心，使用新种子
  `[17,31,53,73,107]`重新确认；完整40层生成网格与阈值不变，不能回写v5。
  v6 H2预检只保留`(radius,stride,R_force,expanded_radius)=(4,15,16,12)`：
  `K=4、p_expand=0`时fit-Gram周期时延比`0.50771`通过，no-Gram的
  `0.65584`失败；H1/H4仍未知，不能据此提前开工。

---

### 阶段 3 — RG-LG-SOMP 核心 + 两周 MVP（S3 + E1 / 工程 Step 3，约第 2 周）

- **① 读什么：** **Cross-Field 精读 RD 机制**（reference→RD→缩小搜索→**错误传播**：初始支持错误如何永久排除真实路径）。**Cho & Ko 2020 精读**（主导频估计 CIR、辅助导频选参数、辅助导频计入公平性）。
- **② 理解什么（本阶段必推）：**
  - 双字典候选集 `C_t = N_r(S_{t-1}) ∪ G_s`（局部细网格 ∪ 全局粗侦察）。
  - off-grid使用连续延迟；`q=4`时scout stride与`q`互素、offset取非零同余类，
    并审计真实延迟到最近scout原子的距离，避免同余共振。
  - off-grid同时报告连续延迟oracle与最近网格oracle；支持按物理delay一对一
    匹配，硬容差`1/(2q)` samples。
  - **E** 监测残差 `r_t` 的条件性统计意义：仅在独立monitor、正确噪声方差、
    固定正确预测器且模型匹配时以1为基准；`r_t≈1`不证明支持正确，也识别不了
    local/full同时失败。
  - 三级升级状态机：`Local → Expanded → Full reset`；六个升级触发量（`03` §8.5 / `02` §2.4）。
  - **H** 平均复杂度模型 `E[C_prop]/C_full ≈ G_local/G + 1/s + p_reset + p_expand·G_expand/G`。
- **③ 复现什么 + 预期：**
  - 局部字典 `local_neighborhood` → 全局侦察 `scout_grid` → fit/monitor 划分 + 全导频最终重估 → 定向扩张（最多一次）→ 周期重置 `R_force` → 安全回退链（local→expanded→full→ridge-LS/DFT-LS-minnorm）。
  - **必做反例：** 人工造一条路径突然跳出局部半径，验证 `Fixed-RD` 连续失锁、`RG-LG-SOMP` 经 scout/monitor 触发升级救回。
  - 跑 **E1**：只在v6准入核心运行1000个**连续off-grid延迟主轨**合成帧
    （50%慢漂移、25%单路径出生、15%消失、10%多路径同变；
    `SNR=15, pilot=1/4, K=4`）。另跑独立小规模on-grid sanity及
    低SNR/高K适用边界，不得并入主统计。对比方法：
    `Full-SOMP / Fixed-RD / Periodic-RD / RG-LG-SOMP / Oracle-RD`。
  - **预期图景：** `Full-SOMP` 最准最慢；`Fixed-RD` 最快但在路径出生处出现连续失锁长尾；`RG-LG-SOMP` 精度贴近 Full、median 时延接近 Fixed-RD、灾难帧被压到 2% 内。
- **Gate E1（六条硬门槛，全过才算 MVP 成功；`03` §13.4）：**

  | 指标 | 门槛 |
  |---|---|
  | 平均候选原子比 | ≤ 0.35 |
  | median 时延 | ≤ 0.60 × Full-SOMP |
  | median 配对 CFR-NMSE 损失 | ≤ 0.5 dB |
  | 相对灾难帧率（Δ CFR-NMSE>3 dB） | ≤ 2% |
  | 结构突变召回 | ≥ 80% |
  | RG-LG 灾难率 | < Fixed-RD |

  每个cell进入E1前还必须满足on-grid Full-SOMP mean `±1`support recall
  `>=0.90`。off-grid oracle健康门独立冻结，不复用on-grid 1.5 dB阈值。
  每种方法的active-band CFR绝对失败率（`NMSE>-5 dB`）同时强制报告；相对标签
  不能掩盖local/full同时失败。失败只允许一次诊断循环（pilot split / 字典归一化 /
  radius / scout_stride）；第二次仍失败 → 停主线，**不下载 Black/Green、不装
  PyTorch、不实现 SBL 方差**。

---

### 阶段 4 — 公开信道回放适配（S5 前半，约第 3 周）

- **① 读什么：** 回看 Berger 2010「仿真信道 vs 实测信道口径差异」；精读 `uwa-channels` 官方 User's Guide 与 `replay.py/unpack.py` 接口。
- **② 理解什么：**
  - 官方 `unpack/replay` 接口与三种跟踪模式的调用差异（第 3 节 I）。
  - 依元数据形成**不跨 split 的连续时间块**；相邻快拍高度相关，不能当独立海试。
  - **通带 vs 基带的适配**：官方回放工作在 48 kHz 通带、`fc=13 kHz`；你的 OFDM 设计在 8 kHz 基带，需下变频/重采样对接（第 3 节 F）。
- **③ 复现什么 + 预期：**
  - 固定 `array_index=0`；用真实 CIR 卷积相同 OFDM 帧；输出 `frame_id/time_block_id`。
  - 用一小段 Blue CIR 回放，检查 replay-reference 指标与时延轨迹。
  - Blue 1单文件初步得到`L=204`（2553快拍、99%能量长度的P95、换算8 kHz
    覆盖安全值）；仍只在Blue 1～10 calibration上正式冻结`L`与CP，记录覆盖率、
    链路开销和hash，CP保持unset。
  - **预期：** 能稳定回放；`replay-reference NMSE`、pilot 预测残差、EVM 数量级合理；时延轨迹随 `phi_hat/theta_hat` 正确漂移；跨语言（Python vs MATLAB 回放器）小样本一致。
- **Gate 4：** Blue 冒烟回放无误；连续时间块索引正确、不跨 split。

---

### 阶段 5 — 强基线（S4，约第 4 周）

- **① 读什么：** **Zou 2024 FTMSBL 精读**（fast marginalized likelihood maximization、避免大矩阵求逆、共同稀疏、停止条件、存储/复杂度）。**Feng 2023 TSBL 精读**（block SMV/MMV、TSBL 与 VBI-TSBL 迭代结构、时间相关）。*Feng 若仍未获取，见附录 A：先用 FTMSBL + 综述里的 SBL 推导替代，不阻塞。*
- **② 理解什么：**
  - SBL 只取**后验均值**，不导出方差、不接神经网络（`01` §6.3 资源边界）。
  - 时间相关 MMV 与行稀疏；FTMSBL 低存储/无矩阵逆机制。
  - 停止条件与迭代次数如何固定，才能公平计时。
- **③ 复现什么 + 预期：**
  - 自实现 TSBL **或** FTMSBL（至少一个），代码标注 `our implementation`。
  - 在核心网格（SNR `{10,15}`、pilot固定为`1/4`）与 proposed **同帧、同 CPU、同单线程 BLAS** 比较 NMSE/BER/BLER/CPU。
  - **预期：** SBL 类基线精度通常 ≥ SOMP，但 CPU 时间显著更高；proposed 的卖点定位在**精度—时延边界**而非绝对最低 NMSE。若 FTMSBL 在核心网格全面更快更准 → 按 `02` §8 聚焦「确定时延/无矩阵逆/嵌入式」或停止主张。
- **Gate 5：** 强基线与 proposed 对齐比较（同帧同 CPU）；实现差异明确写 `our implementation`。

---

### 阶段 6 — 正式合成实验 + 消融 + 复杂度（E2 + E3 + E5，约第 5 周）

- **① 读什么：** 无新论文。回看各机制来源论文，确认消融边界与「不能声称的创新」（`01` §3.3、`02` §5）。
- **② 理解什么：**
  - 正交消融阶梯 A0–A5（每次只改一个因素）：`Full-SOMP → Fixed-RD → Periodic-RD → Local+Scout → +Residual → RG-LG-SOMP`。
  - 配对统计、外层 seed + 内层连续帧块的层级 bootstrap、Holm 多重比较校正。
- **③ 复现什么 + 预期：**
  - **E2** 主网格：`4(SNR)×1(pilot=1/4)×2(ρ)×2(birth)×5(seed)×100 = 4000` 帧，所有方法共享。
  - **E3** 消融：A0–A5 + 单因素扫描（`radius/scout_stride/R_force/monitor_fraction/T/q`）。
  - **E5** 复杂度：`G∈{512,1024,2048,4096}`、`T∈{1,4,8}`、`Kmax∈{4,8,12}`；单线程、100 warm-up + ≥1000 measured、`perf_counter_ns`、分段记录 search/LS/gate/refit。
  - E2/E3的估计质量以active-band CFR为主、CIR为诊断；每个cell与每个K分层均
    报global、逐帧median、绝对失败率，并保留相对Full-SOMP的配对差。
  - **预期：** NMSE–时延 **Pareto 前沿**成形；消融显示每个组件的正交贡献（scout↑新路径召回、residual↓灾难帧、扩张↓无效 full）；理论原子比与实测 CPU 拟合但存在常数偏移（第 3 节 H）。
- **Gate 6：** E2 主结果满足 `02` §11 决策门槛（原子比≤30–35%、median 时延↓40–50%、NMSE 中位损失≤0.5 dB、灾难帧≤2%、突变召回≈80%），且均报告置信区间。

---

### 阶段 7 — 回放泛化 / OOD / 链路（E4 + E6，约第 6–7 周）

- **① 读什么：** 回看 Cho & Ko 的**公平性**要求（辅助导频计入总预算、参数选择+重估全部计时）。
- **② 理解什么：**
  - **OOD 纪律：** Blue 调阈值→冻结；Red 一次开发偏移检查；Black/Green 揭封后**不得调任何参数**。
  - BER/BLER 停止规则（≥100 block errors 或 10000 blocks）、Wilson 区间 / block bootstrap。
  - 统计单位是采集任务/连续 time block，不是单帧；同一时刻不同阵元不算独立样本。
- **③ 复现什么 + 预期：**
  - E4：Blue ID → Red development shift（一次）→ 冻结 commit/config/hash → Black/Green 一次性。
  - E6：完整接收链 QPSK→OFDM→CP→CIR→噪声→CE→均衡→解调→BER/BLER；monitor pilots 计入预算，proposed 最终重估时间计入，fallback 帧不删。
  - **预期：** 判定 H1–H5；跨域（Blue→Red→Black/Green）BLER 与时延曲线；报告最坏域退化；OOD 即使不满足主假设也完整报告。
- **Gate 7：** 阈值在 Blue 冻结；OOD 只报告不调参；灾难帧率在门槛内；H1–H5 有明确接受/降级结论。

---

### 阶段 8 — 论文化（S6，约第 8 周）

- **① 读什么：** 全部论文回看写 Related Work；投稿前重新做**新颖性检索**（IEEE Xplore / Scopus / WoS / Crossref / Google Scholar，记录检索式与日期）。
- **② 理解什么：** 三项主贡献（`02` §7）；允许/禁止表述红线（`02` §6）。
- **③ 复现什么 + 预期：** 主图 6 张（方法流程 / Fixed-RD 失败案例 / NMSE–时延 Pareto / SNR×K / Gate 可靠性 / 跨域）、主表 6 张、必须展示的负结果、10 帧 smoke 复现包、`requirements-lock.txt`、数据 URL+哈希。**预期：** 结构完整初稿 + 可复现发布清单（`03` §28）。

---

### 扩展阶段（可选，仅在 E1–E5 全过后）

- **① 读什么：** **Tian 2024 精读**（`l1-l1` 稀疏鲁棒目标、ADMM/APG/线搜索、脉冲噪声退化）。
- **③ 复现什么 + 预期：** 脉冲噪声（Bernoulli-Gaussian，`p∈{0.01,0.05}`，脉冲/背景比 `{10,20}dB`）比较 SOMP vs 鲁棒 ADMM；diffuse 尾部相图；ICI 压力测试。**预期：** 给出稀疏假设失效边界；**不**在首篇同时开发新字典机制与新鲁棒损失。

---

## 3. 需自己推导的核心公式（集中详述，供各阶段回查）

| 代号 | 主题 | 关键要点（自己推一遍） | 首次用于 |
|---|---|---|---|
| **A** | 观测模型 `y=Ah+n` | OFDM 发射→加 CP→卷积+噪声→去 CP→FFT→`Y_k=H_k X_k+N_k`；`H_k=Σ_l h_l e^{-j2π kτ_l/N}`；导频行拼成 `y=diag(x_p)F_{p,q}h+n`。理解「延迟↔频域线性相位」「块静态假设何时成立」。 | 阶段 1 |
| **B** | 分数延迟字典与离网泄漏 | `τ_g=g/q`；真实延迟落在网格间时泄漏到相邻原子 → 为何过采样、为何支持恢复用 `±1` 容差。 | 阶段 1 |
| **C** | SOMP 联合相关 | `c_g=‖a_g^H R‖₂`：MMV 下用行范数聚合 T 个测量的相关；与单测量 OMP 的差异；共同支持假设。 | 阶段 2 |
| **D** | 伴随算子 | 写出 `A^H`；`⟨Ax,y⟩=⟨x,A^H y⟩`（复内积 `np.vdot`）为何能在 `1e-10` 抓共轭/归一化错。 | 阶段 1 |
| **E** | 监测残差统计 | MMV使用`r_t=‖Y_mon−A_mon Ĥ‖_F²/(N_mon T σ²+ε)`；`σ²=E|n|²`按单个复观测定义。只有独立monitor、正确噪声方差、固定正确预测器和模型匹配时才以1为基准；有限样本/估计误差/off-grid失配会偏移，`r≈1`不证明支持正确。 | 阶段 3 |
| **F** | SNR 定义 × 回放功率 | `SNR_rx=10log10(E|r_clean|²/E|n|²)`；官方回放 2026-07 起**移除输出归一化，功率由 h_hat 承载** → 必须先测无噪声接收功率再定标噪声，`0.05*noisegen` 不对应固定 SNR。 | 阶段 1、4 |
| **G** | NMSE口径 | active-band CFR为主要健康指标，CIR为诊断；global能量比、逐帧dB median和`>-5 dB`绝对失败率三者不可互换，并按K分层。 | 阶段 2 |
| **H** | 平均复杂度模型 | `E[C_prop]/C_full≈G_local/G+1/s+p_reset+p_expand·G_expand/G`；每项来历；理论乘加下降 ≠ 实测墙钟下降（索引/缓存/BLAS 常数）。 | 阶段 3、6 |
| **I** | 回放三种跟踪模式 | `theta_hat`（仅相位）/`phi_hat`（相位+延迟，`drift=phi_hat/(2πfc)`）/无跟踪；`h_hat`=replay-reference 非物理真值。 | 阶段 0、4 |

---

## 4. 决策门槛与失败处理（汇总）

- **阶段级 Gate：** 见各阶段末尾。最前面的硬关卡是 **E0**（实现正确性）与
  **E0b**（Full-SOMP绝对健康），两者均通过后才允许Stage 3；之后才是
  **E1**（MVP六门槛）。v6只允许预注册核心以`PASS_WITH_BOUNDARY`准入，
  且还需先完成H2交错计时和H4事件可行性确认。v5失败证据与v6当前状态以
  `route.md`的最新存档为准。
- **项目级决策门槛（`02` §11）：** E0/E0b先通过；Stage 3使用off-grid主轨；
  平均原子比≤30–35%；median时延↓40–50%；配对CFR-NMSE中位损失≤0.5 dB；
  相对灾难帧率≤2%且各方法绝对失败率完整报告；结构突变召回≈80%；至少一个
  实测回放域BLER近似非劣且有时延收益。全部报告置信区间。
- **失败处理（`03` §27 摘要）：** OMP 趋势错→查算子/FFT/归一化（不进 RD）；Fixed-RD 失锁→加 scout+周期重置（不删帧）；scout 召回低→validation 减 stride（不看 OOD 改）；monitor AUROC 低→加边界/结构触发（不上神经分类器）；时延收益小→共享向量化+报告规模边界（不只优化 proposed）；FTMSBL 全面更优→聚焦确定时延/无矩阵逆或停止主张（不恢复 Score）；OOD 失败→原样报告（揭封后不调参）。

---

## 附录 A — 资料勘误与获取

- **⚠️ 数据集编号纠正：** 历史文档曾写的`zenodo.org/records/19643731`
  **已被官方废弃**（页面标注 Deprecated），活文档现已统一为Zenodo
  `21287414`（"Underwater Acoustic Channel Repository" v1.0，Dataset，
  CC-BY-4.0，完整记录约24.01 GB，`.mat`）。算法MVP不下载Blue；回放冒烟
  `blue_1+blue_noise`约0.206 GB，正式Blue 1～15约3.09 GB，全部Blue
  1～20加噪声约4.12 GB。`E1`通过前不下`Black/Green`。
- **官方MD5：** `blue_1.mat=6776481ad636e40b1d6038fa37121fb7`；
  `blue_4.mat=eaedef33a4bab70ffa6afaa835a897d1`；
  `blue_5.mat=262be5cf3cb79ede4cb04b56c4884a6f`；
  `blue_noise.mat=039ffcd3d74cb87f418b052933e0b750`。MD5核对官方对象，
  本地实验manifest另存SHA-256。
- **Feng 2023（付费墙）：** 合法免费途径——ResearchGate「Request full-text」、邮件问通讯作者（Elsevier 50 天 Share Link）、机构图书馆、NSTL/CALIS 文献传递。**不阻塞**：它是阶段 5 强基线且要自实现，未到手前用 FTMSBL + 综述 SBL 推导替代推进。
- **待补代码：** `uwa-channels/estimate`（官方 CE 参考）；标准 LDPC 实现（阶段 7 编码 BLER）。

## 附录 B — 环境与工程

```bash
conda create -n uwa python=3.11 -y && conda activate uwa
pip install numpy scipy matplotlib pandas h5py tqdm pyyaml pytest ruff psutil pyarrow
pip install -e "python-main/python-main"
pip freeze > requirements-lock.txt
```

- 计时脚本开头设 `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`（单线程可复现计时）。
- 随机性统一 `np.random.default_rng(seed)`；`replay(...)` 的 `start` 必须显式传固定值。
- 代码工程 `uwa-rg-lg-somp/`，顶层包 `rglg`（勿用裸 `signal/`，会覆盖标准库）。
- `.mat` 为 v7.3，必须 `h5py` 读。

## 附录 C — 阶段-周次速查

| 周 | 阶段 | 里程碑 |
|---|---|---|
| 0–1 前 | 0 | 环境 + 数据冒烟 |
| 1 前半 | 1 | 字典/算子/独立物理链单测全绿（Step 1） |
| 1 后半 | 2 | `Pilot-LS-linear`、`DFT-LS-minnorm`、OMP/SOMP + **E0通过并运行E0b**；E0b未过则阻断 |
| 2 | 3 | RG-LG-SOMP + **E1 六门槛** |
| 3 | 4 | Blue 回放适配 |
| 4 | 5 | TSBL/FTMSBL 强基线 |
| 5 | 6 | E2 主网格 + E3 消融 + E5 计时 |
| 6–7 | 7 | E4 回放/OOD + E6 链路 + H1–H5 |
| 8 | 8 | 主图主表 + 初稿 + 复现包 |
