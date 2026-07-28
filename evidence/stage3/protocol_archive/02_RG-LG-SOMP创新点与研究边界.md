# RG-LG-SOMP 创新点与研究边界

> **中文题目建议：**面向时变水声OFDM的残差门控局部—全局双字典SOMP信道估计  
> **英文题目建议：** *Residual-Gated Local-to-Global SOMP for Low-Complexity Channel Estimation in Time-Varying Underwater OFDM*  
> **方案定位：**中等创新、低算力、高可完成性；核心方法不需要GPU、神经网络训练或SBL后验方差。

---

## 1. 研究问题

完整高分辨率稀疏字典能够覆盖路径延迟或延迟–Doppler候选，但每帧都在全部原子上运行SOMP会产生大量相关搜索。固定局部字典虽然快，却可能在路径出生、消失或快速漂移时排除真实支持，形成连续多帧错误传播。

本课题研究：

> 能否只在多数平稳帧运行局部字典SOMP，同时使用低成本全局侦察和独立监测残差识别结构突变帧，并在必要时扩大或重置为完整字典，从而在不显著损失NMSE/BLER的条件下降低平均和尾部CPU时延？

这里的主要目标不是获得绝对最低NMSE，而是建立可复核的“精度—计算—失锁风险”折中。

方法创新之前设置两道不可合并的前置门：E0只验证实现正确性，新增E0b验证
Full-SOMP在当前pilot、停止准则和路径负载下的绝对健康。E0通过但E0b失败时，
不能进入RD路由实验，也不能用“proposed接近full”证明方法有效。

---

## 2. 方法定义

### 2.1 观测模型

对连续`T`个OFDM块，将导频观测写成MMV形式：

\[
\mathbf Y_t=\mathbf A_t\mathbf H_t+\mathbf N_t,
\]

其中：

- \(\mathbf Y_t\in\mathbb C^{N_p\times T}\)：导频观测；
- \(\mathbf A_t\in\mathbb C^{N_p\times G}\)：完整过采样延迟字典对应的感知矩阵；
- \(\mathbf H_t\in\mathbb C^{G\times T}\)：近似行稀疏的路径系数；
- `T=4`为首版建议值；
- 相邻窗口只假设“支持大部分持续”，不假设完全不变。

### 2.2 双字典候选集

上一可靠帧的支持记为`S_prev`。当前候选集为：

\[
\mathcal C_t=
\mathcal N_r(\mathcal S_{t-1})
\cup
\mathcal G_s,
\]

其中：

- \(\mathcal N_r(\mathcal S_{t-1})\)：每个历史支持周围半径为`r`的局部细网格；
- \(\mathcal G_s\)：从完整字典每隔`s`个原子取得的全局粗侦察网格；
- 局部字典负责精确追踪已有路径；
- 全局侦察负责发现局部范围之外的新路径。

### 2.3 三级计算档位

1. **Local：**局部字典与全局粗侦察联合SOMP。
2. **Expanded：**监测异常后把命中区域扩张到更宽的局部字典，再运行一次。
3. **Full reset：**扩张后仍异常，或达到强制重置周期，运行完整字典SOMP。

### 2.4 风险触发量

局部候选估计只使用`fit pilots`。使用固定的`monitor pilots`计算：

\[
r_t=\frac{\|\mathbf Y_{mon,t}-\mathbf A_{mon,t}\widehat{\mathbf H}_t\|_F^2}
{N_{mon}T\widehat\sigma_n^2+\epsilon}.
\]

其中\(\widehat\sigma_n^2=\mathbb E|n|^2\)按单个复观测定义；`T=1`时退化为
单块公式。fit/monitor字典必须从同一个全导频归一化字典按行切出，不能分别归一化。
只有monitor数据未参与支持/系数拟合、噪声方差正确、预测器对monitor可视为固定且
模型无显著失配时，`r_t`才以1为噪声基准。有限样本、估计误差和off-grid泄漏都会
改变其分布；`r_t≈1`既不证明支持正确，也不能排除local与full同时失败。因此它只
是风险分数，不是Bayesian不确定性或独立的正确性证书。

至少满足以下一项即升级计算：

- `r_t > tau_r`；
- 选中的局部原子位于局部搜索边界；
- 局部范围外的全局侦察原子相关峰超过`tau_g`；
- LS矩阵条件数超限；
- 出现NaN/Inf；
- 距上次完整搜索达到`R_force`帧。

字典档位确定后，用全部导频在最终支持上重新做一次LS增益估计。

### 2.5 非创新但必须冻结的实验基座

- 活动协议为v6，总导频比例仅取`1/4`。在`NFFT=1024`、连续512个active
  subcarriers下固定使用标准comb，总导频数为128；每四个频率bin取一个导频，
  对应时延混叠周期为`1024/4=256 samples`，大于当前`L_prelim=204`。
  v6不再使用jittered图案或`{1/8,1/4}`双比例主网格。
- `fit pilots`与`monitor pilots`只能在上述同一个`1/4`总导频集合内固定拆分，
  不得额外增加辅助导频；所有方法共享完整导频位置和总预算。
- band-exclusion路线已作废：它不属于RG-LG-SOMP方法，不再作为配置开关、
  实现变体、消融项或实验分支；SOMP保持标准逐次选原子流程。
- 导频健康用远端相干判断：对all与Stage 3 fit字典归一化列，排除
  `|Delta tau|<4 samples`后最大相干必须`<=0.40`。相邻过采样原子导致的全局
  mutual coherence不用于单独判死刑。
- `L`与CP分别标定。Blue 1单文件按“逐快拍99%累计能量长度的P95”得到
  `L_prelim=204`（8 kHz，待Blue 1～10正式标定）；CP尚未标定且不默认等于
  `L`。
- E0/E0b可以保留on-grid sanity；Stage 3及论文主轨必须用连续off-grid延迟，
  on-grid结果单列且不得并入主统计。
- OMP/SOMP使用`1.10*N_obs*sigma_n^2`噪声一致性残差停止，固定相对阈值关闭；
  `Kmax=8`暂时保留为安全上限，不能因旧实验常到`Kmax`就直接提高。
- v6的小规模H2预检冻结一个候选：
  `(radius,scout_stride,R_force,expanded_radius)=(4,15,16,12)`。
  在`L=204/G=816、K=4、p_expand=0`下，fit-Gram周期重置时延比为
  `0.50771`，无Gram重置为`0.65584`；因此前者仅通过H2必要预检，后者失败。
  H1/H4仍未知，且E0未通过，不能据此启动Stage 3或调门控阈值。

---

## 3. 创新点总表

| ID | 创新点 | 类型 | 创新等级 | 技术/资源/时间可行性 | 主要风险 | 可验证性 |
|---|---|---|---|---|---|---|
| M1 | 局部细搜索与全局粗侦察联合的双字典SOMP | 方法创新 | Medium | 高；NumPy/SciPy即可；1～2周实现 | 粗侦察漏掉弱新径；局部和全局原子相关 | 强：路径出生率、侦察步长和支持召回扫描 |
| M2 | 监测残差、边界命中和周期重置联合的计算升级机制 | 系统架构创新 | Medium | 高；只有2～3个阈值；无需训练 | 低SNR下残差判别力下降；阈值跨域失效 | 强：AUROC、误接纳率、回退率、灾难帧率 |
| M3 | 无额外导频的fit/monitor划分与全导频最终重估 | 实验/接收机设计 | Medium-Low | 很高；改资源映射即可 | monitor过少导致高方差；划分损失候选估计精度 | 强：split比例消融、等总导频比较 |
| M4 | 路径出生后按侦察命中区域定向扩张，而非立即全搜索 | 方法创新 | Medium | 高；局部索引操作 | 多个同时新径使一次扩张不足 | 强：单/多路径出生、扩张次数和时延测试 |
| E1 | “精度—平均时延—P99时延—失锁率”联合评价 | 实验设计创新 | Medium | 高；普通CPU；2～3周正式实验 | 计时受BLAS线程和缓存影响 | 强：固定硬件、单线程/多线程分别报告 |
| A1 | 在公开跨海域水声CIR回放上验证字典路由 | 应用场景创新 | Medium | 高；公开数据；无需海试设备 | 回放CIR不是物理真值；域元数据可能相关 | 强：Blue ID、Red开发偏移、Black/Green冻结OOD |
| T1 | 由局部字典比例、侦察步长和重置概率给出平均复杂度模型 | 理论模型创新 | Low-Medium | 很高；1周内可完成 | 理论乘加下降不等于实际时延下降 | 强：理论比值与实测CPU时间拟合 |

综合判断：**整体创新等级为Medium，可完成性为High，可实验验证性为Strong。**

---

## 4. 各创新点的具体分析

### 4.1 M1：局部—全局双字典

#### 核心创新

不是只用上一帧支持构造局部字典，而是在局部细网格之外始终保留一个低密度全局侦察网格。这样既保留慢变化帧的低开销，又给新路径留出被发现的入口。

#### 可行性

- 技术：只需实现索引集合、SOMP和相关峰计算；
- 资源：8核CPU、16 GB内存即可；
- 时间：基础版本约3～5个工作日；
- 数据：合成路径漂移即可先验证，不依赖大型实测数据。

#### 风险

- 侦察步长过大时弱路径可能处于两个粗原子之间；
- 侦察步长过小时复杂度收益下降；
- 离栅格泄漏可能使多个相邻原子同时变强；
- diffuse tail不满足稀疏假设。

#### 验证

`q=4`时只扫描与`q`互素的`scout_stride={7,15,31}`，主offset取非零同余类并
在validation前冻结；报告真实连续延迟到最近scout原子的距离分布、新路径召回率、
完整搜索触发率、原子数、NMSE和时延。

### 4.2 M2：风险触发的计算升级

#### 核心创新

将计算预算按帧分配：简单帧停在Local，疑难帧进入Expanded，只有少量异常帧使用Full reset。触发不依赖大型神经分类器，而是可解释的监测残差和支持结构信息。

#### 可行性

- 只需验证集选择`tau_r`、`tau_g`和`R_force`；
- 参数数量少，网格搜索只消耗CPU分钟至小时；
- 失败时可以保守地增加重置，不会产生不可恢复的训练失败。

#### 风险

- 同一批导频上计算训练残差会过于乐观，因此必须保留monitor pilots；
- 低SNR时所有候选残差都高，导致频繁完整搜索；
- OOD环境可能使固定阈值失效；
- 过于保守的门控会消除速度收益。

#### 验证

- 保留相对标签`relative_unsafe_local = 1[Delta CFR-NMSE>3 dB]`；
- 同时定义每种方法的绝对失败`absolute_failure = 1[active-band CFR NMSE>-5 dB]`；
- 相对标签回答路由损失，绝对标签识别local与full同时失败；二者不得互相替代；
- 报告AUROC、AUPRC、误接纳率、误升级率、risk–coverage曲线；
- 分SNR报告，不能只报告总体平均。

### 4.3 M3：fit/monitor与最终全导频重估

#### 核心创新边界

辅助导频选择参数已有先例，所以“使用monitor pilots”本身不是新颖点。本课题的价值在于：用它控制局部、扩张和完整字典之间的路由，并在路由后使用全部导频重估增益，保证总导频公平。

#### 风险与验证

扫描`monitor_ratio={0.1,0.2,0.25}`：

- 过小：残差方差大；
- 过大：候选支持估计变差；
- 主值先取0.2；
- 标准comb总导频位置及fit/monitor拆分位置一旦冻结，所有方法共享。

### 4.4 M4：定向扩张

若全局侦察在局部范围外发现强相关原子，不立即恢复整个完整字典，而是围绕该原子增加一个局部簇。该设计使单个或少量新路径只支付一次局部扩张成本。

风险是多个新路径同时出现时可能反复扩张。首版规定最多扩张一次；仍异常则完整重置，避免算法分支无限增长。

### 4.5 E1：尾部风险实验

只报告平均时延会掩盖完整重置产生的长尾。论文必须同时报告：

- median、P90、P95、P99时延；
- 每帧搜索原子数；
- local/expanded/full比例；
- 连续失锁长度；
- `Delta CFR-NMSE > 3 dB`相对灾难帧率；
- 每种方法active-band CFR NMSE`>-5 dB`的绝对失败率；
- 新路径出现到恢复正确支持的帧数。

### 4.6 T1：平均复杂度模型

完整SOMP主要相关搜索复杂度近似为：

\[
C_{full}\propto K N_p T G.
\]

若局部字典大小为`G_local`、侦察步长为`s`、完整重置概率为`p_reset`，则首阶平均复杂度比为：

\[
\frac{\mathbb E[C_{prop}]}{C_{full}}
\approx
\frac{G_{local}}{G}+\frac{1}{s}+p_{reset}
+p_{expand}\frac{G_{expand}}{G}.
\]

该式只用于解释趋势。论文仍须实测端到端CPU时间，因为索引、缓存、BLAS线程和最终LS会造成常数开销。

### 4.7 基线健康、指标和命名边界

E0与E0b必须产生不同的机器可读结论：

- **E0实现性门：**受控无噪声恢复、物理链/尺度、参考与优化SOMP一致、噪声生成
  和配对契约正确；
- **E0b健康门：**all/fit远端相干通过；在v6 Stage 3准入核心
  `pilot=1/4、SNR=15 dB、K=4、全部rho`的每个K分层中，Full-SOMP的
  active-band CFR绝对失败率不超过5%，逐帧相对`Oracle-support-LS`的CFR
  gap P90不超过1.5 dB，且on-grid `±1`细格support recall均值不低于0.90。
  完整`SNR={0,5,10,15} × K={4,...,8}`网格仍须报告；核心之外是适用边界，
  不参与硬PASS。

主要健康指标是active-band CFR NMSE；CIR NMSE是次要诊断。两者均报告：

1. 跨帧累加能量后的global NMSE；
2. 逐帧dB NMSE的median；
3. `NMSE>-5 dB`绝对失败率。

上述三口径还须按真实路径数`K`分层，不能用总体或单一median代替。1.5 dB
取Stage 3相对灾难阈值3 dB的一半，使baseline P90误差小于待判效应尺度；旧
median gap 3 dB不能提供这种分辨力，只作历史诊断。非稀疏基线
必须同时包含并明确命名`Pilot-LS-linear`与`DFT-LS-minnorm`；论文不得泛称“LS”
或只与较弱的线性插值基线比较。旧协议报告仅作只读存档，不得作为v6准入结论，
也不得追改；正式v6 E0/E0b必须使用新的run ID和未参与v5的种子。

**前序正式状态（2026-07-26）：**v5 E0/E0b run
`Stage_Output/Stage_two/runs/e0_20260726T073353749592Z`结果为**FAIL**。40/40个
逐K分层均已观察；核心4层中3层通过，唯一失败层为
`rho=0.95、pilot=0.25、SNR=10 dB、K=4`，其oracle gap P90为
`2.911754 dB>1.5 dB`，而CFR disaster为0、mean `±1` recall为1.0。
边界诊断失败29/36。all/fit字典的far coherence分别为
`0.127404/0.243118`，均通过0.40门槛。因此失败不能归因于pilot远端相干，
也不能由disaster或recall通过项抵消；Stage 3继续阻断，不启动RD阈值调优。
v6据此预注册规则矩形核心
`pilot=1/4、SNR=15 dB、K=4、全部rho`；SNR定标、K分布、完整40层生成网格和
所有健康阈值不变，核心变为2层、边界38层。v6使用新种子
`[17,31,53,73,107]`重新确认；在新run完成前不得把v5改称PASS，Stage 3继续
阻断。最新执行状态和证据索引以`route.md`为准。

off-grid主轨分别使用`Oracle-continuous-delay-LS`与
`Oracle-nearest-grid-LS`，将basis mismatch和离散搜索误差分开；支持匹配按
物理delay一对一执行，硬容差为`1/(2q)` samples。off-grid健康阈值单独标定，
不得复用on-grid oracle gap。

---

## 5. 与最接近工作的边界

| 已有工作 | 已有内容 | 本课题必须证明的差异 |
|---|---|---|
| Berger et al., 2010 | UWA多载波稀疏字典与压缩感知 | 不声称首次把OMP用于水声OFDM |
| Qiao et al., 2019 | 预计算、低复杂度OMP、相邻块跟踪 | 双字典、独立监测、定向扩张和安全重置必须做正交消融 |
| Cho & Ko, 2020 | 用辅助导频自适应选择去噪窗口 | monitor不是单独贡献；贡献是字典计算路由 |
| Tarboush et al., 2023/2024 | 相邻子阵RD与模型门控 | 从THz子阵迁移到UWA时间帧不等于自动新颖；必须解决路径出生与错误传播 |
| Feng et al., 2023 | TSBL/VBI-TSBL利用时间相关 | proposed不计算SBL后验，比较重点是精度—时延边界 |
| Zou et al., 2024 | 快速TMSBL、低存储 | 必须与FTMSBL在同一CPU、同一帧上比较 |
| Tian et al., 2024 | 脉冲噪声下鲁棒ADMM | 不把鲁棒损失作为首篇主创新 |

截至当前的初步检索没有确认一篇与“局部细字典+全局粗侦察+独立监测残差+定向扩张+周期重置+跨海域回放”完全相同的UWA-OFDM论文，但这不是正式的新颖性证明。投稿前必须再次检索IEEE Xplore、Scopus、Web of Science、Crossref和Google Scholar，并记录检索日期、查询式和排除理由。

---

## 6. 允许和禁止的论文表述

### 6.1 允许的谨慎表述

- “We propose a residual-gated local-to-global dictionary routing scheme...”
- “The method allocates full-dictionary computation only to frames flagged as structurally unsafe...”
- “A coarse global scout mitigates support exclusion caused by purely local tracking...”
- “Experiments characterize the accuracy–latency–failure trade-off on synthetic truth and measured-channel replay...”

### 6.2 禁止的表述

- “首次使用OMP进行水声信道估计”；
- “首次利用相邻帧支持”；
- “首次提出reduced dictionary”；
- “首次使用辅助导频自适应选择信道估计器”；
- “获得Bayesian uncertainty”；
- “实测CIR就是物理真值”；
- “在所有水声信道上优于SBL/TSBL”；
- “理论复杂度下降等同于实时功耗下降”。

---

## 7. 论文的三项主贡献

建议只主张三项：

1. **Adaptive local-to-global dictionary routing。**利用历史支持构造局部细字典，并保留粗粒度全局侦察以发现新路径。
2. **Residual-gated safe escalation。**使用独立监测导频、边界命中和周期性重置，在Local、Expanded和Full之间分配计算。
3. **Resource-and-failure-aware evaluation。**在合成路径突变和公开跨海域回放上，同时评估NMSE/BLER、平均与P99时延、搜索比例、回退率和连续失锁。

若其中任何一项实验不成立，应降低主张，不用另外堆叠神经网络挽救结果。

---

## 8. 主要风险与收敛路线

| 风险 | 早期信号 | 处理方式 | 可发表收敛方向 |
|---|---|---|---|
| Full-SOMP绝对健康不足 | E0正确但E0b的CFR失败率、oracle gap或support recall分层超限 | 查pilot远端旁瓣、噪声一致性停止和尺度；新协议重跑或收窄范围 | 基线可恢复性/适用边界的诚实负结果 |
| `L`或CP未经正式标定 | 把Blue 1初步`L=204`直接当CP，或无法说明覆盖率/开销 | Blue 1～10上分别正式标定并冻结`L`与CP | 报告窗口覆盖—计算—保护开销边界 |
| H2与H4互相挤压 | 只有很大的`R_force`满足时延，周期失锁上界随之变长 | 先做合法stride的交错计时预检，再由事件轨检验H4；不得拼接Gram时延和no-Gram内存 | 明确时延—内存—安全三者边界 |
| 完整字典本来就很小，RD速度收益不足 | `G<=512`时median时延差很小 | 使用真实需要的4倍分数延迟字典；不得人为放大无意义字典 | 报告适用字典规模边界 |
| 全局侦察漏弱新径 | 路径出生召回低 | 减小stride、使用两级粗细侦察、缩短强制重置周期 | 侦察分辨率—复杂度相图 |
| 低SNR频繁重置 | `p_reset>0.5` | SNR分层阈值只在validation冻结；低SNR保守回退 | 明确方法只在中高SNR节省计算 |
| monitor残差判别力弱 | AUROC<0.7 | 加边界命中和support-change特征；若仍失败则用固定周期重置 | 固定周期RD的诚实结果 |
| diffuse信道破坏稀疏性 | full SOMP也不优于`Pilot-LS-linear`或`DFT-LS-minnorm` | 增加稀疏性诊断并回退到明确命名的非稀疏基线，或限定论文范围 | 稀疏—弥散适用边界 |
| FTMSBL更快且更准 | 核心网格全面落后 | 聚焦无矩阵逆、确定时延和嵌入式实现；若仍无优势停止投稿主张 | 公平负结果/benchmark |
| OOD阈值失效 | Black/Green误接纳升高 | OOD仅报告，不重新调阈值；强调周期重置安全性 | 跨域失效分析 |

---

## 9. 资源与周期评估

| 项目 | 建议预算 |
|---|---:|
| 主要硬件 | 6～8核CPU，16 GB RAM |
| GPU | 不需要 |
| 纯合成算法MVP数据 | 不需要Blue下载；建议10 GB工作空间 |
| Blue回放冒烟 | `blue_1 + blue_noise`约0.206 GB |
| 正式Blue 1～15 split | 约3.09 GB下载；含中间结果建议至少30 GB可用磁盘 |
| 全部Blue / 完整Zenodo记录 | 约4.12 GB / 约24.01 GB；若全保留需额外中间结果空间 |
| MVP计算 | 5～15 CPU-hour |
| 正式计算 | 30～100 CPU-hour，视字典和BLER停止规则而定 |
| MVP周期 | 2周 |
| 完整实验与初稿 | 6～8周 |

这只是阶段预算，不是性能保证。达到每个阶段的硬门槛后才进入下一阶段。

唯一有效数据记录为[Zenodo 21287414](https://zenodo.org/records/21287414)，
`19643731`已标记Deprecated。至少校验以下官方MD5：

| 文件 | 官方MD5 |
|---|---|
| `blue_1.mat` | `6776481ad636e40b1d6038fa37121fb7` |
| `blue_4.mat` | `eaedef33a4bab70ffa6afaa835a897d1` |
| `blue_5.mat` | `262be5cf3cb79ede4cb04b56c4884a6f` |
| `blue_noise.mat` | `039ffcd3d74cb87f418b052933e0b750` |

---

## 10. 投稿定位

### 10.1 首选现实路线

- OCEANS会议：先验证算法与回放结果；
- *Applied Acoustics*：低复杂度水声信道估计与实测回放；
- *IEEE Access*：系统架构、复杂度与充分实验。

### 10.2 更高目标需要的附加证据

若考虑*IEEE Journal of Oceanic Engineering*，至少增加一项：

- 新的水池/湖试或硬件在环实验；
- 嵌入式CPU/ARM能耗与实时性测量；
- 更强的支持恢复/风险触发理论；
- 多通道阵列和跨环境稳定结果。

仅有合成数据和Python墙钟时间时，不宜把投稿目标定得过高。

---

## 11. 决策门槛

只有依次满足以下条件，才把RG-LG-SOMP写成完整方法论文：

1. E0实现正确性门通过；
2. E0b导频健康，以及v6准入核心逐K分层的active-band CFR绝对失败率、
   oracle gap P90和support recall通过；边界分层完整报告；
3. Stage 3主轨为off-grid，连续/最近网格oracle分开，独立on-grid sanity不并入主统计；
4. 平均候选原子比例不超过完整字典的30%～35%；
5. median CPU时延至少下降40%～50%；
6. 核心条件下相对full-SOMP的配对CFR NMSE中位损失不超过0.5 dB；
7. 结构突变实验中`Delta CFR-NMSE>3 dB`相对灾难帧率不超过2%，并报告各方法绝对失败率；
8. 重置机制对结构突变的召回率达到80%左右；
9. 至少一个公开实测回放域上保持BLER近似非劣且具有时延收益。

任何门槛都应报告置信区间。未通过时按第8节收敛，不再恢复SBL+Score主线。

> **2026-07-27 状态指针：**本节九项门槛的逐项现状、v7/v8 协议修订后的
> 主张边界与表述红线更新，见文末 §12 执行记录（§1–§11 冻结正文不回写）。

---

## 12. 执行记录：v7/v8 修订后的主张边界与创新点现状（2026-07-27 追加）

> **本节性质：**带日期的执行记录附录，遵循"冻结文本不回写"纪律——
> §1–§11 的规范性文本与历史判决保持原样；v7/v8 的规范性定义以
> [protocol_v7_aperture.md](uwa-rg-lg-somp/docs/protocol_v7_aperture.md)、
> [protocol_v8_escalation.md](uwa-rg-lg-somp/docs/protocol_v8_escalation.md)
> 为准；论文披露义务清单见
> [audit_v7v8_deviation_register.md](uwa-rg-lg-somp/docs/audit_v7v8_deviation_register.md)。

### 12.1 协议演化一览

| 协议 | 单因素 | 作用域 | E1 判定 |
|---|---|---|---|
| v6（mvp.yaml，冻结基线） | — | G=816 | **FAIL 定格**（gate1 0.369、gate2 1.23→等价加速测量 0.90） |
| v7 = 跨规模精度口径锚定 | 灾难/unsafe 标签体系（+规模与几何缩放作用域） | G=1632（q=8、radius=8 格、expanded=24、stride=31） | **PASS，八子门全过**（0.189/0.440/0.000/−1.60/0/1.0%/100%/0.010<0.158） |
| v8 = 升级语义修订 | boundary 触发降级审计 + 状态继承乘子解耦（1.129133） | G=816（v6 几何不变） | **FAIL 定格，7/8 门过**（唯 gate2=0.687，CI [0.664,0.711]；gate1 0.212 修复） |

框定：v8 占用 03 §11.2 的"一次单因素结构修订"配额（针对 H1/H2 失败）；
v7 归属本文件 §8 风险表第 4 行预注册的收敛路线（"报告适用字典规模边界"
的全门重跑升格形态）。两个新协议的诊断循环配额均未使用。

### 12.2 §11 决策门槛逐项现状

| §11 条目 | 现状 |
|---|---|
| 1-2 E0/E0b | v6 PASS_WITH_BOUNDARY（核心 2/2）；v5 FAIL 冻结 |
| 3 off-grid 主轨双 oracle | q=4 与 q=8 均已执行（q=8：basis 3.05 dB、search≈0，`stage3_v7_g1632_health_...181533`）；on-grid ±1 准入在两个规模均 PASS |
| 4 原子比 ≤30-35% | **两规模满足**：0.189（G=1632）/0.212（G=816） |
| 5 时延降 40-50% | **规模条件**：G=1632 降 56%（判门级）、G≥1632 预检级降 52-73%；G=816 仅降 31%（FAIL 定格，根因=安全开销地板） |
| 6 配对中位损失 ≤0.5 dB | 两规模均 0.000 dB；锚定口径下 −1.60 dB 更优 |
| 7 灾难率 ≤2% + 绝对失败同报 | G=816：0.7%（标签严于原门）。G=1632：**冻结原口径 9.3% 不过**，预注册锚定/conjunction 口径 1.0% 过——必须以"口径修订下通过"表述并附双口径表 |
| 8 突变召回 ≈80% | rescue 口径（剔 death，证据完备）100%/87.5%；含 death 恰 80%（裕度零） |
| 9 回放域 BLER 非劣 | **未满足**（Stage 4 未开始）→ 贡献 3 未闭合，"完整方法论文"先决条件缺最后一环 |
| CI 要求 | 已补（层级 bootstrap，全部与判决一致；v7 gate4b CI 上界恰触 0.020） |

### 12.3 创新点现状（对 §3 总表的状态更新）

| ID | 现状 | 关键证据 |
|---|---|---|
| M1 双字典 | **优势保留**（候选压缩两规模硬证据）；scout 的升级触发角色休眠（全程 0 次），候选集角色弱存证（反例预检 1 条轨道 scout 直捕） | 0.189/0.212；Fixed-RD 失锁反例 |
| M2 风险触发升级 | **保留且被消融性发现精简强化**：实际有效通道=monitor（事件帧残差 14.6-46.3，绝对失败 FAR=0 全网格）+R_force；boundary 被证为净成本（v6 中 74% 升级 boundary-only 且全部良性），v8 降级为审计字段 | 升级率 53.9%→11.3%；灾难 0.7-1.0% vs 15.5-15.8% |
| M3 fit/monitor+全导频重估 | **完整保留**，是安全主张支柱；代价首次定量化：G=816 时延地板（local 帧比值 0.66，gate2 剩余差距的构成） | v8 gate2 归因 |
| M4 定向扩张 | **需实质降级**："scout 命中→定向扩张"链路全部 E1 零次发生；v8 中 expanded 仅 1 帧。降为机制描述，不作主张 | v7 expanded 80 帧均由 boundary/monitor 驱动 |
| E1 评价设计 | 保留并加强：双口径同报表、失锁 max 3/1 vs 25 帧、恢复 0-5 帧、CI 全套 | supplements 补算 |
| A1 回放验证 | 未开始（Stage 4） | — |
| T1 复杂度模型 | 趋势成立（候选比→时延比单调），常数项为安全开销地板 | E5+v7/v8 计时 |

### 12.4 表述红线更新（对 §6 的追加，audit 裁定）

- "v7 PASS"必须始终写成"**预注册口径修订下的规模条件 PASS**"并附双口径
  表；禁止表述为冻结门电池下通过。
- 安全主张写"核心条件内（SNR=15、K=4、合成 off-grid、G∈{816,1632}）
  跨规模、跨协议版本一致成立"；禁止"无条件"。
- 跨规模对比（升级率 19.8% vs 53.9% 等）必须披露 jitter 1/q 缩放带来的
  动态难度混杂（G=1632 轨道物理漂移减半）。
- G∈{3264,4080} 的速度数字只能以"预检级（200 帧）"引用；判门级仅 G=1632。
- M2 机制描述按协议版本区分（v6/v7 含 boundary 触发；v8 降级审计）；
  M4 不得写成已验证的贡献。
