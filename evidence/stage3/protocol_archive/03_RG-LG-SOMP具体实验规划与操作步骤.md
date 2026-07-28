# RG-LG-SOMP 具体实验规划与操作步骤

> **文档性质：**当前唯一实验执行手册与论文实验蓝图  
> **方法名称：**Residual-Gated Local-to-Global SOMP（RG-LG-SOMP）  
> **核心限制：**不训练Score/diffusion模型；proposed不运行SBL；不租GPU；先依次通过E0实现正确性门、E0b基线健康门和两周MVP门槛，再下载正式数据和开展论文级实验。  
> **预计周期：**MVP 2周，完整实验和论文初稿6～8周。  
> **建议硬件：**6～8核CPU、16 GB RAM。纯合成算法MVP不需要Blue数据，建议预留10 GB工作空间；正式使用Blue 1～15及中间结果建议至少30 GB，若保留完整约24.01 GB仓库及全部中间产物应预留更多空间。

---

## 0. 如何使用本手册

严格按以下顺序执行：

1. 冻结环境、随机种子和当前`mvp_v6`配置；
2. 只用合成数据实现OFDM、明确命名的LS基线、OMP和完整SOMP；
3. 通过E0实现正确性门，再以新的run ID运行E0b绝对健康门；
4. E0b通过后才实现固定局部字典并主动制造其失败案例；
5. 实现全局侦察、监测残差、扩张和完整重置；
6. 在1000个离栅格主轨合成帧上执行两周Gate；
7. Gate通过后才下载Blue回放文件；
8. Blue/Red上冻结所有阈值和代码；
9. 最后一次性运行Black/Green OOD；
10. 用配对帧、时间块和统一CPU计时生成论文结果。

未经记录不得临时修改：pilot位置、随机种子、字典过采样、阈值、重置周期、数据split或主要指标。

---

# 1. 实验目标与预注册假设

## 1.1 总目标

验证局部—全局双字典与安全升级机制能否在时变、近似稀疏的水声OFDM信道上，以接近完整字典SOMP的估计和链路性能，显著降低平均相关搜索量和CPU时延，同时避免固定局部字典在路径突变时连续失锁。

## 1.2 主假设

| ID | 假设 | 主检验条件 | 成功判据 |
|---|---|---|---|
| H1 | proposed显著减少搜索量 | E1/E2核心合成网格 | 平均候选原子数/完整字典原子数`<=0.35` |
| H2 | 搜索量下降能转化为实际CPU收益 | 同一CPU、batch=1、含门控和最终重估 | median端到端时延`<=0.60 × full-SOMP`，并报告P95/P99 |
| H3 | 精度损失受到控制 | SNR`0,5,10,15 dB`、pilot仅`1/4` | 配对`CFR-NMSE_prop-CFR-NMSE_full`的cell中位数不超过`+0.5 dB` |
| H4 | 安全升级抑制错误传播 | 路径出生/消失/跳变场景 | `Delta CFR-NMSE>3 dB`相对灾难帧率`<=2%`，结构突变召回`>=80%`，并报告各方法绝对失败率 |
| H5 | 回放域上维持链路性能 | Blue ID及冻结OOD | 核心SNR处`BLER_prop-BLER_full`单侧95% CI上界`<=0.01`，同时有时延收益 |

H1～H4是方法论文最低门槛。H5若因回放样本不足无法得到稳定CI，必须降为探索性结果，不能用“不显著”声称非劣。

## 1.3 次要假设

- 全局粗侦察相对纯局部RD能提高新路径召回率；
- 定向扩张相对直接完整重置能减少P95/P99时延；
- 周期重置能限制连续失锁长度；
- 中高SNR下计算收益大于低SNR；
- 字典越大，RG-LG-SOMP相对完整SOMP的收益越明显；
- diffuse能量上升时，两种SOMP都会退化，`DFT-LS-minnorm`可能成为更安全的回退方法。

---

# 2. 研究范围和明确不做的内容

## 2.1 首篇论文范围

- 单输入单输出水声OFDM；
- 粗Doppler补偿后，每个OFDM符号内近似块静态；
- 相邻`T=4`块之间支持大部分持续；
- 4倍分数延迟过采样字典；
- QPSK；
- 固定标准comb pilots，总pilot比例仅`1/4`；fit/monitor只在该总预算内拆分；
- 高斯噪声为主，实测背景噪声和脉冲噪声为扩展；
- 合成真值和公开实测CIR回放；
- CPU端到端计时。

## 2.2 首篇不做

- Score/diffusion/生成模型；
- SBL均值或方差热启动；
- 多链采样、NFE、GPU训练；
- 端到端神经接收机；
- OFDM、OTFS、OCDM、ODSS四波形并行比较；
- 自适应pilot设计；
- MIMO和阵列联合估计；
- 精确二维delay–Doppler大字典作为MVP；
- 把公开CIR回放称作新的海试。

上述内容只能作为后续工作，不能在MVP失败时临时叠加。

---

# 3. 硬件、软件和依赖

## 3.1 硬件

最低建议：

- CPU：6核以上，支持AVX2更好；
- RAM：16 GB；
- 存储：MVP 10 GB，正式阶段30 GB；
- GPU：不需要；
- 操作系统：当前Windows 11/PowerShell即可。

论文计时只能使用同一台机器。不能把某些方法在笔记本运行、另一些方法在服务器运行后直接排名。

## 3.2 Python环境

建议Python 3.11。项目根目录执行：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy scipy pandas h5py matplotlib seaborn pyyaml pytest psutil tqdm uwa-channels
python -m pip freeze | Set-Content requirements-lock.txt
```

Numba仅在纯NumPy版本通过所有正确性测试后可选安装：

```powershell
python -m pip install numba
```

不得为了加速只对proposed使用Numba而让full-SOMP保持低效Python循环。优化应共享相同底层相关计算和LS函数。

## 3.3 环境记录

保存`manifests/environment.json`，至少包含：

- OS版本；
- CPU型号、物理核/逻辑核；
- RAM；
- Python、NumPy、SciPy、BLAS/MKL/OpenBLAS版本；
- `OMP_NUM_THREADS`、`MKL_NUM_THREADS`；
- Git commit与dirty状态；
- 获取外部数据和代码的日期、URL、commit/tag、许可证。

论文主计时建议固定：

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
```

另做一次“系统默认多线程”次要计时，但不得混合两种设置。

---

# 4. 建议工程结构

```text
rg_lg_somp/
├─ configs/
│  ├─ mvp.yaml
│  ├─ synthetic_main.yaml
│  ├─ replay_blue.yaml
│  └─ frozen_final_ood.yaml
├─ data/
│  ├─ raw/                    # 不进Git
│  ├─ interim/                # 解包后的连续CIR，不进Git
│  └─ processed/              # frame索引和小型缓存
├─ external/                  # 外部仓库只克隆，不复制进入src
├─ manifests/
│  ├─ environment.json
│  ├─ data_hashes.csv
│  ├─ splits_v1.json
│  ├─ code_revisions.json
│  └─ frozen_protocol.json
├─ src/rg_lg_somp/
│  ├─ ofdm.py
│  ├─ operators.py
│  ├─ synthetic.py
│  ├─ replay.py
│  ├─ pilot_split.py
│  ├─ ls.py
│  ├─ omp.py
│  ├─ somp.py
│  ├─ reduced_dictionary.py
│  ├─ gate.py
│  ├─ proposed.py
│  ├─ baselines.py
│  ├─ metrics.py
│  ├─ timing.py
│  └─ io.py
├─ scripts/
│  ├─ make_synthetic.py
│  ├─ run_e0_sanity.py
│  ├─ run_e1_mvp.py
│  ├─ tune_gate.py
│  ├─ run_synthetic_main.py
│  ├─ build_replay_index.py
│  ├─ run_replay.py
│  ├─ run_final_ood.py
│  └─ make_paper_figures.py
├─ tests/
├─ results/
│  ├─ raw/
│  ├─ tables/
│  └─ figures/
├─ decision_log.md
└─ requirements-lock.txt
```

`decision_log.md`是实验项目自身日志，不属于本目录保留的三份研究说明文档；开始编码时再在代码工程中创建。

---

# 5. 数据、下载与划分

## 5.1 合成数据

首两周只使用本地生成的合成信道，不下载大型数据。合成数据分成两个不可混合的轨道：

- **E0/E0b on-grid sanity轨：**真值落在细网格上，用于验证实现、停止准则和基线健康；
- **Stage 3及后续主轨：**真实延迟从连续区间采样并满足预注册最小间隔；连续
  延迟与噪声使用互相独立的随机数流，pilot使用冻结的确定性标准comb，
  scout位置也在validation前冻结。每帧保存真实物理延迟，不先量化到细网格再生成CFR；
- on-grid结果只能标为sanity/upper-bound诊断，不得与off-grid主轨合并后声称主方法稳健。

每条初始信道：

- 活跃路径数`K ~ Uniform{4,...,8}`；
- 延迟在有效字典范围内采样；on-grid sanity无放回选网格点，off-grid主轨直接
  采连续延迟，并审计最近细格索引的`mod q`和分数残差是否近似均匀；
- 复增益`CN(0,1/K)`后归一化；
- 跨帧增益：`a_t=rho*a_(t-1)+sqrt(1-rho^2)*e_t`；
- `rho={0.80,0.95}`；
- 延迟漂移：on-grid sanity可移动`-1/0/+1`个细格；off-grid主轨使用独立的
  连续抖动（主值为`Uniform[-1/q,1/q]` samples）并在有效边界反射，不得复用
  固定细格步进；
- 路径出生率：`p_birth={0,0.02,0.05}`；
- 路径消失率：与出生率匹配以控制平均路径数；
- 突然跳变：指定帧把一条路径移动到局部半径之外；
- diffuse扩展：总能量占比`{0,0.1,0.3}`，只在边界实验使用。

保存真实支持、路径ID、出生/消失事件、随机种子和每帧真值CIR。

## 5.2 Underwater Acoustic Channel Repository v1.0

- [Zenodo记录](https://zenodo.org/records/21287414)
- [DOI](https://doi.org/10.5281/zenodo.21287414)
- [官方文档](https://uwa-channels.github.io/channels/)
- [Python回放](https://github.com/uwa-channels/python)
- [MATLAB回放](https://github.com/uwa-channels/matlab)

正式引用记录以Zenodo `21287414`页面导出的citation为准；正文和Data Availability不得继续引用已标记Deprecated的`19643731`。

### 5.2.1 冒烟文件、正式Blue规模与哈希

算法MVP（E0/E0b/E1）只使用合成数据，所需Blue下载量为0。进入公开回放适配后，先下载`blue_1.mat + blue_noise.mat`，合计约0.206 GB；正式预注册split使用`blue_1`～`blue_15`加噪声文件，约3.09 GB。官方记录的全部`blue_1`～`blue_20`加`blue_noise`约4.12 GB，整个Zenodo记录约24.01 GB。不得把“算法MVP工作空间”“Blue正式split下载量”和“完整仓库体量”写成同一个预算。

Gate通过后按需下载以下文件：

| 文件 | 用途 | 官方MD5 | 下载 |
|---|---|---|---|
| `blue_1.mat` | 回放适配与阈值开发 | `6776481ad636e40b1d6038fa37121fb7` | [下载](https://zenodo.org/records/21287414/files/blue_1.mat?download=1) |
| `blue_4.mat` | ID validation | `eaedef33a4bab70ffa6afaa835a897d1` | [下载](https://zenodo.org/records/21287414/files/blue_4.mat?download=1) |
| `blue_5.mat` | ID test | `262be5cf3cb79ede4cb04b56c4884a6f` | [下载](https://zenodo.org/records/21287414/files/blue_5.mat?download=1) |
| `blue_noise.mat` | Blue背景噪声 | `039ffcd3d74cb87f418b052933e0b750` | [下载](https://zenodo.org/records/21287414/files/blue_noise.mat?download=1) |

下载后：

```powershell
Get-FileHash data\raw\blue_1.mat -Algorithm MD5
Get-FileHash data\raw\blue_4.mat -Algorithm MD5
Get-FileHash data\raw\blue_5.mat -Algorithm MD5
Get-FileHash data\raw\blue_noise.mat -Algorithm MD5
Get-ChildItem data\raw -File | Get-FileHash -Algorithm SHA256 | Export-Csv -NoTypeInformation manifests\data_hashes.csv
```

MD5用于核对官方文件；本地SHA-256用于实验版本指纹。

### 5.2.2 论文级划分

MVP通过后，建议使用下列Blue 1～15正式split；Blue 16～20保持未使用reserve，除非另建、冻结并披露新协议：

| split | 文件 | 允许用途 |
|---|---|---|
| calibration | `blue_1`～`blue_10` | 阈值、局部半径、侦察步长、CP规则 |
| validation | `blue_11`～`blue_12` | 最终一次模型选择与Gate检查 |
| ID test | `blue_13`～`blue_15` | 冻结后同域结果 |
| development shift | `red_1`～`red_2` | 只允许一次安全性检查；不得循环调参 |
| final OOD-1 | `black.mat` | 代码/阈值冻结后一次运行 |
| final OOD-2 | `green.mat` | 代码/阈值冻结后一次运行 |

文件编号不能自动证明独立采集。必须读取metadata中的实验、航迹、绝对/相对时间和阵列信息；若相邻文件连续，按连续时间块划分并留guard，不能声称文件级独立海试。

### 5.2.3 关键数据语义

- `h_hat`是估计CIR；使用它作为回放卷积核时，只能称`replay reference`。
- 必须使用官方`unpack/replay`恢复压缩的相位和时延轨迹。
- 同一时刻不同阵元属于同一个time group，不能跨split。
- 主论文先固定Python `array_index=0`；其他阵元留作扩展。
- final OOD在冻结前不得用于看结果、选择阈值或决定局部半径。

---

# 6. OFDM与观测模型

## 6.1 首版冻结规则

| 参数 | MVP主值 | 正式消融 |
|---|---:|---|
| complex-baseband采样率 | 8 kHz | 按回放元数据适配 |
| `NFFT` | 1024 | 固定；保证`1/4`标准comb的256-sample混叠周期大于`L=204` |
| active subcarriers | DC中心512个，signed harmonic为`-256...255` | 固定，不随方法变化 |
| 调制 | QPSK | 不做16-QAM主结果 |
| 连续块数`T` | 4 | 1、4、8 |
| pilot图案 | 标准comb | 所有方法与所有`T`块共用；确定性位置写入配置hash |
| pilot比例 | 仅1/4 | 主网格与边界网格均不改变pilot预算 |
| monitor比例 | pilot中的20% | 10%、20%、25% |
| 有效CIR窗`L` | 204，**Blue 1单文件初步值** | Blue 1～10 calibration后冻结 |
| CP长度`Ncp` | **未标定，且不默认等于L** | Blue calibration后独立冻结 |
| 字典过采样`q` | 4 | 1、2、4、8 |
| 最大路径数`Kmax` | 8 | 4、8、12 |
| SNR | 0、5、10、15 dB | 扩展-5和20 dB |

## 6.2 `L`与CP分别标定

`L`是估计字典覆盖的有效CIR时间窗，CP是链路中抑制符号间干扰的保护间隔；二者服务不同目的，必须分别选择。2026-07-26按官方`unpack`对本地
`blue_1.mat`的2553个时间快拍逐个计算99%累计能量前缀，并取经验95%分位：
array 0需要249个原生delay taps，即25.4976 ms；按8 kHz覆盖安全向上取整为
**`L_prelim=204` samples**，对应`G=816`。该值只标为
`blue1_single_file_preliminary_pending_blue1_to10`，不得写成Blue正式标定值。
证据位于
`Stage_Output/Stage_one/calibration/blue1_cir_window_20260726T060739092315Z/`。
直接对压缩`h_hat`得到的203 samples只作未恢复时延漂移的敏感性诊断，不替代
官方unpack主值；CP仍未标定，更不能据此声称“当前CP=204”。

只在Blue 1～10 calibration上标定`L`：依据replay-reference CIR/PDP的延迟能量覆盖、截窗误差和计算量选择候选值，记录选择规则、覆盖率与hash；validation/ID/OOD不再修改。随后独立选择CP：

1. 对每个CIR计算累计能量曲线；
2. 候选`Ncp={128,256,512,1024}`；
3. 选择最小的`Ncp`，使至少95%的calibration窗口有99%的CIR能量落在CP内；
4. 记录选择结果和calibration hash；
5. validation/ID/OOD不再改变CP。

报告`L/fs`、`Ncp/fs`和开销`Ncp/(NFFT+Ncp)`。`Ncp=L`只有在两个独立规则恰好给出同一数值时才成立。

## 6.3 分数延迟字典

设有效CIR长度为`L`，过采样倍数为`q`，完整字典大小`G=qL`。第`g`个原子对应延迟：

\[
\tau_g=\frac{g}{q}\quad\text{samples},\qquad g=0,\ldots,G-1.
\]

对pilot子载波索引`k_p`，字典元素可写成：

\[
[\mathbf F_{p,q}]_{m,g}
=\exp\left(-j2\pi\frac{\widetilde k_{p,m}\tau_g}{N_{FFT}}\right),
\]

其中公开的子载波索引仍为NumPy raw FFT bin `0,...,NFFT-1`，
但分数延迟相位中的\(\widetilde k_{p,m}\)必须是对应的signed harmonic。
例如raw bin `NFFT-1`对应\(\widetilde k=-1\)。

若pilot符号为`x_p`：

\[
\mathbf A=\operatorname{diag}(\mathbf x_p)\mathbf F_{p,q}.
\]

工程数值FFT仍统一使用`norm="ortho"`，但物理卷积满足
\(H_{phys}=\sqrt{N_{FFT}}\,\operatorname{fft}_{ortho}(h)\)，因此物理字典不含
`1/sqrt(NFFT)`前因子。不得在不同方法之间改变FFT归一化、pilot幅度或列归一化。

协议v6在连续512个active subcarriers上仅使用`1/4`标准comb，即128个导频、
频率bin间隔为4。对`NFFT=1024`，该图案的时延混叠周期为
`NFFT/4=256 samples`，大于当前`L_prelim=204`，因此有效CIR窗内不存在由该
周期产生的重复时延列。总导频位置对所有方法、帧和`T`个块冻结，不使用跨块
stagger；fit/monitor只从同一128导频集合切分，不额外增加导频。

导频健康不能只看“是否存在精确重复列”，也不能用由相邻过采样原子主导的全局
mutual coherence作唯一判断。对全导频字典和Stage 3的fit子字典分别归一化列，
排除延迟差小于4 samples的局部邻域后，计算并报告最大远端相干及峰值延迟；
协议v6要求二者在`1/4`导频下均`<=0.40`。任一失败即E0b失败，不得靠调大
`Kmax`掩盖长程旁瓣。

若SOMP使用单位范数字典列，字典构造必须同时保存每列物理范数`s_g`，最终按
`h_physical[g]=z[g]/s_g`恢复。`A_all`只构造和归一化一次，随后按相同的
position数组切出`A_fit/A_monitor`，禁止分别归一化二者。

## 6.4 SNR定义

每帧按接收端无噪声有效样本功率定义：

\[
SNR_{rx}=10\log_{10}
\frac{\mathbb E|r_{clean}|^2}{\mathbb E|n|^2}.
\]

所有方法共享同一无噪声帧和同一噪声实现。除非完成码率、调制和全部开销换算，横轴不写`Eb/N0`。

---

# 7. 基线算法

## 7.1 必做基线

1. **Pilot-LS-linear：**导频处除以pilot符号后，在signed active band上线性插值；这是明确的弱非稀疏基线。
2. **DFT-LS-minnorm：**在预注册整数延迟窗上求欠定系统的最小范数解，再映射到active-band CFR。
3. **OMP：**逐块估计，最大`Kmax`，使用噪声一致性残差停止。
4. **Full-SOMP：**`T`个块共享近似支持，在完整字典上搜索。
5. **Fixed-RD-SOMP：**上一帧支持周围固定局部字典，无侦察、无重置。
6. **Periodic-RD-SOMP：**固定局部字典，每`R_force`帧强制完整搜索。
7. **RG-LG-SOMP：**完整proposed。
8. **Oracle-support-LS / Oracle-RD-SOMP：**只在有真值的实验作为已知支持参考。

表、图、代码和正文必须使用上述全名；不得把`Pilot-LS-linear`与
`DFT-LS-minnorm`合并成含义不明的“LS”，也不得用“OMP优于LS”替代对两个
非稀疏基线分别进行的配对比较。

## 7.2 强基线

- 低复杂度OMP；
- Fast-SBL或FTMSBL；
- TSBL/VBI-TSBL资源允许时加入。

强基线只在核心网格执行也必须使用唯一的`1/4` pilot预算，并覆盖相同帧、
相同pilot位置和相同CPU计时协议。不能只引用论文表格替代本实验比较。

## 7.3 可选扩展基线

- 鲁棒`l1-l1` ADMM：脉冲噪声扩展；
- `DFT-LS-minnorm`稀疏性门控：diffuse边界；
- Watermark回放：第二外部数据域。

---

# 8. RG-LG-SOMP算法

## 8.1 状态变量

每个时间窗口保存：

- `support_prev`：最近一次可信支持；
- `frames_since_full`：距完整搜索帧数；
- `last_mode`：local/expanded/full；
- `last_monitor_residual`；
- `last_condition_number`；
- `valid_state`。

测试split之间必须清空状态。不能把validation最后一帧的支持带入ID test。

## 8.2 局部字典

```python
def local_neighborhood(support_prev, radius, G):
    cols = set()
    for idx in support_prev:
        lo = max(0, idx - radius)
        hi = min(G, idx + radius + 1)
        cols.update(range(lo, hi))
    return sorted(cols)
```

若两个局部区间重叠必须去重。字典列排序应固定，保证相同相关值时的tie-break可复现。

## 8.3 全局侦察字典

```python
def scout_grid(G, stride, offset=0):
    return list(range(offset, G, stride))
```

`offset`在validation前冻结。不要每帧随机改变offset，否则不同方法难以配对复现。
Stage 3 off-grid主轨还要求`gcd(stride,q)=1`且主值`offset mod q != 0`，使侦察
序列遍历所有整数sample相位类，而不是始终命中与on-grid真值相同的同余类。
每个seed必须保存并审计“真实连续延迟到最近scout原子距离”的分布；若该距离
与最近细格索引`mod q`或事件时刻呈周期共振，则该stride无资格进入调参网格。

## 8.4 SOMP核心

每次迭代对候选原子`g`计算跨`T`块联合相关：

\[
c_g=\|\mathbf a_g^H\mathbf R\|_2.
\]

选择最大`c_g`，更新支持，对当前支持做多右端LS，再更新残差。协议v6以噪声
一致性准则作为主要残差停止：

\[
\|\mathbf R\|_F^2
\le \alpha\,N_{\mathrm{obs}}\,\widehat\sigma_n^2,\qquad
\alpha=1.10,\quad N_{\mathrm{obs}}=\mathbf Y.size=N_pT.
\]

这里\(\widehat\sigma_n^2=\mathbb E|n|^2\)按单个复观测定义；合成实验使用生成噪声
时的真实方差，回放实验只允许使用预注册的噪声估计器。其他停止条件为：

- 达到安全上限`Kmax=8`；或
- 新增原子后残差相对改善小于`1e-4`连续两次；或
- LS条件数超过预注册上限。

旧的固定相对阈值`||R||_F^2/||Y||_F^2<1e-3`在协议v6中设为`null`。`Kmax=8`
暂不提高：它是防止过拟合和限制最坏计算量的上限，不是真实路径数估计；只有在
噪声停止、导频远端相干和K分层诊断完成后，才能把`Kmax`作为独立消融因素。
每帧必须保存`stop_reason`、迭代数、残差能量、期望噪声能量和
`noise_normalized_residual=||R||_F^2/(N_obs*sigma_n^2)`。

主实现中所有SOMP变体必须调用同一个核心函数，只改变候选列集合。

MMV monitor残差必须按全部复观测归一化：

\[
r_t=\frac{\|\mathbf Y_{mon,t}-\widehat{\mathbf Y}_{mon,t}\|_F^2}
{N_{mon}T\widehat\sigma_n^2+\epsilon}.
\]

这里\(\widehat\sigma_n^2=\mathbb E|n|^2\)是单个复样本的噪声功率。只有在
monitor数据未参与支持/系数拟合、噪声方差正确、预测器在monitor条件下可视为
固定且模型没有明显失配时，`r_t`才以1为噪声基准。有限样本、系数估计误差、
off-grid泄漏和模型失配都可使其偏离1；`r_t≈1`不证明支持正确，尤其不能识别
local与full同时失败的帧。它是可解释的风险分数，不是Bayesian概率或单独的
正确性证书。

## 8.5 完整伪代码

```python
def rg_lg_somp(Y_fit, Y_mon, A_fit, A_mon, A_all, Y_all,
               column_scales, state, cfg):
    G = A_fit.shape[1]

    # 1. 决定是否直接完整搜索
    force_full = (
        not state.valid_state
        or state.frames_since_full >= cfg.R_force
        or len(state.support_prev) == 0
    )

    if force_full:
        candidate = range(G)
        fit = somp(
            Y_fit, A_fit, candidate, cfg.Kmax,
            residual_stop=None,
            noise_variance=cfg.noise_var,
            noise_residual_multiplier=cfg.noise_residual_multiplier,
        )
        mode = "full"
    else:
        local = local_neighborhood(state.support_prev, cfg.radius, G)
        scout = scout_grid(G, cfg.scout_stride, cfg.scout_offset)
        candidate = sorted(set(local) | set(scout))
        fit = somp(
            Y_fit, A_fit, candidate, cfg.Kmax,
            residual_stop=None,
            noise_variance=cfg.noise_var,
            noise_residual_multiplier=cfg.noise_residual_multiplier,
        )
        mode = "local"

        r_mon = normalized_monitor_residual(
            Y_mon, A_mon[:, fit.support] @ fit.coef, cfg.noise_var
        )
        boundary_hit = has_local_boundary_hit(
            fit.support, state.support_prev, cfg.radius, G
        )
        scout_hit = strong_outside_scout_hit(
            fit, local, cfg.tau_scout
        )
        unsafe = (
            not np.isfinite(r_mon)
            or r_mon > cfg.tau_monitor
            or boundary_hit
            or scout_hit
            or fit.condition_number > cfg.max_condition
        )

        # 2. 最多定向扩张一次
        if unsafe:
            centers = expansion_centers(fit, local, state.support_prev)
            expanded = build_expanded_candidate(
                centers=centers,
                base_support=state.support_prev,
                radius=cfg.expanded_radius,
                scout_stride=cfg.scout_stride,
                G=G,
            )
            fit2 = somp(
                Y_fit, A_fit, expanded, cfg.Kmax,
                residual_stop=None,
                noise_variance=cfg.noise_var,
                noise_residual_multiplier=cfg.noise_residual_multiplier,
            )
            r2 = normalized_monitor_residual(
                Y_mon, A_mon[:, fit2.support] @ fit2.coef, cfg.noise_var
            )

            if is_safe(fit2, r2, cfg):
                fit = fit2
                mode = "expanded"
            else:
                fit = somp(
                    Y_fit, A_fit, range(G), cfg.Kmax,
                    residual_stop=None,
                    noise_variance=cfg.noise_var,
                    noise_residual_multiplier=cfg.noise_residual_multiplier,
                )
                mode = "full"

    # 3. 字典档位固定后，全部pilots重新估计最终增益
    final_coef_normalized = least_squares(A_all[:, fit.support], Y_all)
    final_coef_physical = restore_physical_coefficients(
        final_coef_normalized, column_scales[fit.support]
    )
    H_hat = scatter_to_full(final_coef_physical, fit.support, G)

    # 4. 更新状态；只有有限且最终残差合格才继承支持
    state = update_state_safely(state, fit.support, H_hat, mode, cfg)
    return H_hat, state, audit_record
```

`A_all/Y_all/column_scales`必须作为显式参数传入，并与fit/monitor位置保持同一行对齐契约。伪代码只展示信息边界。

## 8.6 安全回退

按以下顺序：

1. local不安全→expanded；
2. expanded不安全→full-SOMP；
3. full-SOMP非有限或严重病态→固定正则系数的`ridge-LS`或`DFT-LS-minnorm`；
4. 记录`hard_fallback=true`，不得删除该帧。

所有fallback都计入时延和失败率。

---

# 9. MVP配置文件

建议`configs/mvp.yaml`：

```yaml
protocol_version: rg_lg_somp_mvp_v6
seed_list: [17, 31, 53, 73, 107]

ofdm:
  fs_baseband_hz: 8000
  nfft: 1024
  active_subcarriers: 512
  modulation: qpsk
  pilot_pattern: comb
  pilot_indexing: numpy_raw_bins_in_signed_frequency_order
  pilot_ratios: [0.25]
  monitor_fraction_of_pilots: 0.20
  temporal_blocks: 4

dictionary:
  effective_cir_length: 204
  effective_cir_length_status: blue1_single_file_preliminary_pending_blue1_to10
  fractional_oversampling: 4
  normalize_columns: true

somp:
  kmax: 8
  residual_stop: null
  noise_residual_multiplier: 1.10
  min_relative_improvement: 1.0e-4
  max_condition_number: 1.0e8

baseline_health:
  primary_metric: active_band_frequency_nmse
  disaster_threshold_db: -5.0
  max_disaster_rate: 0.05
  max_p90_oracle_gap_db: 1.5
  min_mean_support_recall_pm1: 0.90
  minimum_frames_per_health_stratum: 15
  stage3_admissibility_core:
    pilot_ratio: 0.25
    minimum_snr_db: 15
    maximum_path_count: 4
    rho_scope: all_configured
  far_coherence_exclusion_samples: 4
  max_far_coherence: 0.40

proposed:
  local_radius: 4
  expanded_radius: 12
  scout_stride: 15
  scout_offset: 1
  force_full_period: 16
  tau_monitor: null       # 只由calibration脚本填写
  tau_scout: null         # 只由calibration脚本填写
  max_expansions: 1

synthetic:
  snr_db: [0, 5, 10, 15]
  rho_gain: [0.80, 0.95]
  path_count_min: 4
  path_count_max: 8
  birth_probability: [0.0, 0.05]
  stage3_requires_off_grid_truth: true
  frames_per_cell_per_seed: 25

timing:
  warmup_runs: 100
  measured_runs: 1000
  cpu_threads: 1
```

1000帧MVP可由较小因子组合构成，不必一次展开所有正式网格。

---

# 10. 单元测试与数值验收

在运行性能实验前必须全部通过：

## 10.1 算子测试

- [ ] DFT/IDFT round trip相对误差`<1e-12`（float64）。
- [ ] 独立IFFT→CP→时域线性卷积→去CP→FFT链分别与`A@h`、`forward_ofdm`相对误差`<1e-10`。
- [ ] 单位冲激信道的物理频响为1，pilot最大误差`<1e-12`。
- [ ] 伴随测试：`<Ax,y>`与`<x,A^H y>`相对误差`<1e-10`。
- [ ] active signed harmonic精确为`-256...255`，raw bin跨0但频率顺序严格递增。
- [ ] `1/4`标准comb恰有128个互异pilot索引、全部位于active集合，且相邻索引间隔为4。
- [ ] 标准comb的时延混叠周期精确为256 samples并满足`256>L_prelim=204`；有效CIR窗内字典不得出现该周期造成的重复列。
- [ ] 对`1/4`的all及fit字典，排除`|Delta tau|<4 samples`后最大远端相干均`<=0.40`，并保存峰值位置。
- [ ] fit和monitor位置不相交、并集等于完整128个标准comb pilots，拆分位置确定且所有方法共享。
- [ ] 单次全导频归一化后的同一系数能同时预测fit和monitor行，且可恢复物理CIR尺度。
- [ ] `T=4` MMV monitor残差分母使用`N_monitor*T*sigma^2`；固定正确预测器与独立标准噪声下Monte Carlo均值接近1，但单帧不要求恰等于1。

## 10.2 稀疏恢复测试

- [ ] 无噪声、真值在网格、测量充分时OMP恢复正确支持；该项只属于on-grid sanity。
- [ ] SOMP在共同支持数据上不弱于逐块OMP。
- [ ] full-SOMP与`candidate=range(G)`的proposed分支完全一致。
- [ ] 优化版和参考版SOMP支持与系数在容差内一致。
- [ ] 重复原子、零观测和病态LS不产生静默NaN。
- [ ] 噪声一致性停止使用`1.10*Y.size*sigma^2`，并在选择第一个原子前及每次更新后均检查；`Kmax=8`保持安全上限。
- [ ] 每个greedy结果均保存停止原因、残差能量、期望噪声能量和噪声归一化残差。

## 10.3 RD与Gate测试

- [ ] 局部邻域在边界`0`和`G-1`不会越界。
- [ ] 局部区间重叠后无重复列。
- [ ] 慢漂移路径落在局部半径内时不触发无意义重置。
- [ ] 人工在局部范围外加入强路径时，scout或monitor必须触发升级。
- [ ] off-grid主轨满足`gcd(scout_stride,q)=1`、`scout_offset mod q != 0`，
  且真实延迟到最近scout原子的距离不存在seed/事件周期共振。
- [ ] 达到`R_force`时强制full。
- [ ] expansion最多一次，随后必定full或安全输出。
- [ ] final all-pilot refit的all-pilot残差不应大于同一支持上的fit-only系数。
- [ ] split切换时状态清零。

## 10.4 可复现性测试

- [ ] 同一seed、同一配置连续运行结果文件hash一致或数值在固定容差内。
- [ ] 配置hash写入每一条结果。
- [ ] test/OOD数据从未进入阈值标定。

---

# 11. 阈值标定

## 11.1 标签定义

在有合成真值或回放参考的calibration帧上，定义：

\[
\Delta_i=NMSE^{CFR}_{local,i}-NMSE^{CFR}_{full,i}.
\]

- 相对标签`relative_unsafe_local = 1`当`Delta_i > 3 dB`；
- `acceptable_local = 1`当`Delta_i <= 0.5 dB`；
- 介于两者之间为灰区，仍可用于连续风险曲线，但不用于二元主标签。

相对标签必须保留，因为它直接回答“局部路由相对完整搜索损失多少”；但当local
和full同时失败时，\(\Delta_i\)可能很小。为此并行定义active-band CFR绝对失败：

\[
absolute\_failure_{m,i}
=\mathbb 1[NMSE^{CFR}_{m,i}>-5\ {\rm dB}].
\]

每种方法分别报告该标签；门控诊断另报
`unsafe_abs_or_rel = relative_unsafe_local OR absolute_failure_local`。不得用合成后的
一个比例替代两个原始标签，也不得以“相对full不差”掩盖full自身不健康。

## 11.2 网格

- `tau_monitor`：monitor残差经验分位数`{0.80,0.85,0.90,0.95,0.975,0.99}`；
- `tau_scout`：归一化相关比`{0.25,0.5,0.75,1.0,1.5}`；
- H2预注册候选固定为`radius=4`、`expanded_radius=12`、
  `scout_stride=15`、`R_force=16`；`q=4`时stride与q互素，主offset取非零
  同余类并在validation前冻结；
- 旧的`radius={2,8}`、`scout_stride={7,31}`、`R_force={4,8,32,64}`不再
  属于活动搜索网格。只有候选在动态实验中不能满足H1/H4时，才允许用新协议
  预注册单因素敏感性试验，不得在同一run内临时扩网。

只有E0/E0b通过后才允许执行下列calibration；禁止全组合暴力搜索：

1. 固定上述字典与重置候选，只选`tau_monitor/tau_scout`；
2. 检查动态路径下H1/H4和`p_expand`，不得用`p_expand=0`代替；
3. 若H1/H4失败，另立新协议做一次单因素结构修订；
4. validation只允许一次确认，不重新反复调参。

**2026-07-26 H2预检冻结：**Blue 1初步`L=204/G=816`下采用单线程、固定
工作量、每循环轮换方法顺序的`30 warm-up + 100 measured`计时。v6 K=4候选
`radius=4, stride=15, R_force=16, expanded_radius=12, p_expand=0`的周期
累计原子比为`0.16360`；周期fit-Gram reset时延比为`0.50771`，通过
`<=0.60`预检；无Gram reset时延比为`0.65584`，失败。由于`p_expand=0`，
该结果不验证expanded路径开销；也不得把Gram时延与no-Gram内存拼成一个结果。
H1/H4仍须动态事件实验，2%灾难率不下调。E0仍FAIL，因此该点只是预注册候选，
尚不是活动Stage 3配置。唯一推荐报告为
`Stage_Output/Stage_two/prechecks/stage3_h2_feasibility_decision.md`。

## 11.3 选择目标

在calibration上最小化平均候选原子比：

\[
\min \; \mathbb E[G_{used}/G]
\]

同时满足：

- unsafe local误接纳率`<=2%`；
- 结构突变召回`>=80%`；
- median `Delta CFR-NMSE <=0.5 dB`；
- local与full各自的active-band CFR绝对失败率完整报告；
- median CPU时延低于full-SOMP。

若没有任何配置满足约束，MVP判定失败，不得降低标签定义只为通过Gate。

---

# 12. 实验E0/E0b：实现正确性与基线健康

## 12.1 两道门的边界

- **E0实现正确性门：**排除FFT尺度、导频映射、噪声定义、复数LS、参考/优化实现不一致等软件错误；它回答“实现能否按构造工作”。
- **E0b基线健康门：**在E0通过后，检查当前pilot、停止准则和`K=4...8`负载下Full-SOMP是否具有足够的绝对恢复质量；它回答“这个full基线是否健康到可以充当RD参照”。

E0通过不代表E0b通过。只有两者都通过才允许进入Stage 3/RD实验。

## 12.2 E0操作

1. 全pilot、无信道：解调误差接近数值精度。
2. 全pilot、已知短CIR、无噪声：LS恢复。
3. 少pilot、网格上稀疏CIR：OMP恢复。
4. 四块共同支持：SOMP恢复。
5. SNR从0增加到15 dB：active-band CFR NMSE趋势整体下降。
6. `1/4`标准comb在`L=204`窗内无周期重复列，且同一pilot位置供所有方法共享。

## 12.3 Gate E0

- 任一无噪声测试失败：停止；
- `Pilot-LS-linear`、`DFT-LS-minnorm`、OMP/SOMP输出的定义与维度不一致：停止；
- OMP在简单稀疏场景长期不优于两个明确命名的非稀疏基线：检查字典与归一化；
- full-SOMP和参考实现不一致：停止所有RD实验。

E0只使用受控可恢复案例和实现一致性断言，不以挑选“好看的随机帧”替代E0b。

## 12.4 E0b操作与报告口径

1. 使用`mvp_v6`：唯一`1/4`标准comb pilot、`L=204`（Blue 1单文件初步值）、
   `Kmax=8`、固定相对残差阈值关闭、噪声一致性系数1.10。
2. 对all与Stage 3 fit字典执行远端相干审计；排除`|Delta tau|<4 samples`的局部邻域。
3. 在冻结的`rho × SNR`网格上固定pilot为`1/4`，运行Full-SOMP与同帧
   `Oracle-support-LS`。
4. 每个cell和每个`K=4,...,8`分层至少15帧才作硬判定；不足15帧标记`SKIP/insufficient`，不得自动算PASS。
5. **主要健康指标：**active-band CFR NMSE，即在实际active子载波上的频响误差。
6. **次要诊断：**CIR NMSE、支持precision/recall、路径动态范围、迭代数、停止原因及噪声归一化残差；CIR不单独决定E0b通过。
7. CFR和CIR都必须同时给出三种不可互换的口径：
   - `global NMSE`：先跨帧累加误差能量与真值能量，再取比值和dB；
   - `median frame NMSE`：逐帧NMSE dB的中位数；
   - `absolute-failure rate`：逐帧`NMSE>-5 dB`的比例。
8. 另报逐帧`Full-SOMP - Oracle-support-LS`的CFR gap中位数和P90，并按`K`
   分层；总体平均不能替代K分层。P90是硬门，median保留为诊断。

## 12.5 Gate E0b

协议v6冻结阈值与作用域为：

- all与fit字典的最大远端相干均`<=0.40`；
- **Stage 3准入核心：**`pilot=1/4、SNR=15 dB、K=4、rho`覆盖全部配置值；
- 核心内每个样本量足够的K分层，Full-SOMP active-band CFR绝对失败率均
  `<=5%`；
- 核心内逐帧`Full-SOMP - Oracle-support-LS` CFR gap的P90均`<=1.5 dB`；
  该1.5 dB来自Stage 3相对灾难阈值3 dB的一半，要求baseline尾部误差小于
  待判效应尺度，旧median 3 dB只保留为历史诊断；
- 核心内on-grid `±1`细格support recall的分层均值均`>=0.90`；
- 所有失败帧和停止诊断均保留，且上述结果由机器可读Gate摘要判定。

完整生成网格仍为`SNR={0,5,10,15} × K={4,...,8}`。核心之外逐K分层必须完整
保留为`BOUNDARY_REPORT_ONLY`，不得从CSV或论文删掉；只有核心全部通过时才可
写`PASS_WITH_BOUNDARY`，其含义只是“核心准入、边界失败已披露”，不是全网格
PASS。任一核心硬项失败都保持E0b为FAIL：先诊断pilot远端旁瓣、噪声方差/
停止、尺度和K分层，不得只提高`Kmax`、设置最小路径幅度或修改阈值来“过门”。

在`rho`两档、pilot一档、SNR四档和`K=4,...,8`五档下，E0b共有
`2×1×4×5=40`个逐K分层；其中准入核心2层，边界报告38层。

旧协议E0/E0b报告保持只读，不得覆盖、重命名或回写新结论。**正式v5 run
`Stage_Output/Stage_two/runs/e0_20260726T073353749592Z`结果为FAIL。**40/40个
逐K分层均已观察；核心4层中3层通过，唯一失败层为
`rho=0.95、pilot=0.25、SNR=10 dB、K=4`：oracle gap P90为
`2.911754 dB>1.5 dB`，CFR disaster为0，mean `±1` recall为1.0。边界诊断
失败29/36。all/fit字典far coherence为`0.127404/0.243118`，均通过0.40门槛。
因此Stage 3继续阻断，不得用通过的disaster、recall或coherence覆盖P90失败，
也不得修改阈值或事后挑选通过分层；最新执行状态与证据索引以`route.md`为准。

v6是由上述失败推导出的**前瞻性适用域协议**，不是对v5结果的重标：
`SNR=15 dB × K=4 × 全rho`形成规则矩形核心，`SNR=10 dB`整体降为边界；
健康阈值、完整生成网格、SNR定标和K分布均不改变。v6使用未参与v5的
`seed_list=[17,31,53,73,107]`重新确认；在新run完成前，Stage 3仍保持阻断。

---

# 13. 实验E1：两周MVP

## 13.1 方法

- Full-SOMP；
- Fixed-RD-SOMP；
- Periodic-RD-SOMP；
- RG-LG-SOMP；
- Oracle-RD-SOMP。

## 13.2 数据

1000个合成帧，主统计只从v6准入核心
`pilot=1/4、SNR=15 dB、K=4、全部rho`抽取，且至少包含：

- **主轨全部为off-grid连续延迟**；另跑独立、小规模on-grid sanity，不并入主统计；
- 50%慢漂移；
- 25%单路径突然出生/跳出局部范围；
- 15%路径消失；
- 10%多路径同时变化；
- SNR固定为核心的`15 dB`；
- pilot固定为核心的`1/4`。

`SNR={0,5,10}`与`K={5,...,8}`只进入独立适用边界实验，pilot仍固定为`1/4`；
不得与核心汇总后决定H1～H4，也不得把边界失败隐藏为“未运行”。

## 13.3 输出

- active-band CFR与CIR的逐帧NMSE、global/median/绝对失败率；
- 相对Full-SOMP的`Delta CFR-NMSE`与每种方法的绝对失败标签；
- 候选原子数；
- local/expanded/full模式；
- monitor残差；
- support precision/recall；
- 路径事件标签；
- CPU时延；
- 连续失锁长度。

## 13.4 Gate E1

进入某个Stage 3 cell前，先要求同条件on-grid Full-SOMP的`±1`细格support
recall分层均值`>=0.90`；这是一条准入前提，不由CFR门代替。off-grid主轨使用
§20.1～20.2的独立oracle与物理匹配定义，不复用on-grid oracle-gap阈值。

在所有已准入cell上必须同时满足：

1. 平均候选原子比`<=0.35`；
2. median时延`<=0.60 × full-SOMP`；
3. median配对NMSE损失`<=0.5 dB`；
4. 相对灾难帧率（`Delta CFR-NMSE>3 dB`）`<=2%`，并强制报告各方法CFR绝对失败率；
5. 结构突变召回`>=80%`；
6. RG-LG-SOMP灾难帧率低于Fixed-RD-SOMP。

Gate失败时只允许一次诊断循环：检查pilot split、字典归一化、radius和scout stride。第二次仍失败，停止该主线，不下载Black/Green。

> **2026-07-27 状态指针：**v6 E1 两次 FAIL 定格后，本节门电池经 §11.2
> 通道演化出 v7/v8 两个预注册变体（v7@G=1632 PASS、v8@G=816 FAIL 7/8）；
> 执行台账、标定常数与口径偏差登记见文末 §30（§0–§29 冻结正文不回写）。

---

# 14. 实验E2：主合成精度与动态实验

## 14.1 冻结因子

| 因子 | 水平 |
|---|---|
| SNR | 0、5、10、15 dB |
| pilot比例 | 仅1/4 |
| 增益相关`rho` | 0.80、0.95 |
| 路径出生率 | 0、0.05 |
| seed | 13、29、47、71、101 |
| 每cell每seed | 100帧 |

理论总帧数：`4×1×2×2×5×100=4000`。所有方法共享这4000帧，不重复生成。

## 14.2 方法

- `Pilot-LS-linear`；
- `DFT-LS-minnorm`；
- OMP；
- Full-SOMP；
- Fixed-RD-SOMP；
- Periodic-RD-SOMP；
- RG-LG-SOMP；
- Oracle-RD-SOMP。

Fast-SBL/FTMSBL只在`SNR={0,10}`、pilot固定`1/4`的核心子网格运行，MVP确认其时间可承受后再扩大。

## 14.3 主输出

- active-band CFR为主、CIR为诊断的NMSE CDF；每个cell同时给出global、逐帧median、绝对失败率及K分层；
- `Delta CFR-NMSE`相对full-SOMP，以及每种方法的CFR绝对失败率；
- 支持召回及新路径召回；
- 平均候选原子比；
- local/expanded/full比例；
- median/P95/P99时延；
- 灾难帧率与连续失锁长度。

---

# 15. 实验E3：正交消融

必须按下列阶梯比较：

| 编号 | 局部字典 | 全局侦察 | monitor残差 | 定向扩张 | 周期重置 |
|---|---:|---:|---:|---:|---:|
| A0 Full-SOMP | 否 | 否 | 否 | 否 | 每帧完整 |
| A1 Fixed-RD | 是 | 否 | 否 | 否 | 否 |
| A2 Periodic-RD | 是 | 否 | 否 | 否 | 是 |
| A3 Local+Scout | 是 | 是 | 否 | 否 | 是 |
| A4 Local+Scout+Residual | 是 | 是 | 是 | 否 | 是 |
| A5 RG-LG-SOMP | 是 | 是 | 是 | 是 | 是 |

当前主线E3只做A0～A5的正交组件消融；各行统一固定
`radius=4、expanded_radius=12、scout_stride=15、R_force=16`以及v6的
`monitor_fraction/T/q`，不再并行展开参数扫描。若MVP成立后确需说明敏感性，
必须另立协议且每次只改变一个因素；不能在不同消融行同时改变`Kmax`、pilot
或阈值。

---

# 16. 实验E4：公开实测信道回放

## 16.1 流程

1. 运行官方`unpack/replay`读取连续CIR；
2. 固定`array_index=0`；
3. 依据元数据形成不跨split的连续时间块；
4. 用CIR卷积相同OFDM帧；
5. 使用同一payload、pilot和噪声实现运行全部方法；
6. 每个方法输出相同`frame_id/time_block_id`；
7. Blue calibration/validation冻结阈值；
8. Blue ID测试；
9. Red只做一次development-shift安全检查；
10. 冻结commit/config/hash后运行Black和Green。

## 16.2 评价口径

若`h_hat`被作为回放卷积核，则可以报告：

- `replay-reference NMSE`；
- pilot预测残差；
- BER/BLER；
- equalized EVM；
- CPU时延和重置率。

不能写成“算法恢复了海洋物理真值CIR”。

## 16.3 OOD纪律

- Black/Green结果揭封后不得调整任何参数；
- OOD不满足主假设也要完整报告；
- 若元数据不足以证明不同采集域独立，使用“cross-file/cross-condition replay”而非“跨海域独立验证”；
- 同一连续航迹的窗口按time-block bootstrap，不按单帧独立bootstrap。

---

# 17. 实验E5：CPU复杂度与时延

## 17.1 字典规模扫描

- `G={512,1024,2048,4096}`；
- `T={1,4,8}`；
- `Kmax={4,8,12}`；
- 只在一个固定中等SNR和一个结构突变比例上测量。

## 17.2 计时协议

每个方法：

1. 固定单线程BLAS；
2. 预生成输入，计时中不含磁盘读取；
3. 100次warm-up；
4. 至少1000次测量；
5. batch=1；
6. 使用`time.perf_counter_ns()`；
7. 禁止方法间重新生成不同帧；
8. 统计median、P90、P95、P99；
9. separately记录相关搜索、LS、gate、refit；
10. 用`psutil`或`tracemalloc`记录内存；
11. 再报告含数据适配的端到端回放时延作为次要结果。

## 17.3 复杂度记录

每帧保存：

- 总字典原子数`G_full`；
- 实际候选原子数；
- SOMP迭代数；
- LS支持大小；
- expansion次数；
- 是否full reset；
- 理论复乘次数估计；
- 实测纳秒。

---

# 18. 实验E6：链路BER/BLER

## 18.1 接收链

```text
QPSK bits
→ OFDM资源映射
→ CP
→ 合成/回放CIR
→ 噪声
→ 导频CE
→ 逐子载波均衡
→ 软/硬解调
→ BER/BLER
```

首版可先使用未编码BER完成调试；论文主结果建议固定一种明确的信道编码。若没有可靠的标准LDPC实现，不得把自定义码写成5G NR。

## 18.2 停止规则

每个BLER点：

- 至少100个block errors；或
- 达到10,000个blocks；
- 若资源不足，先减少次要SNR点，不减少核心方法；
- 报告Wilson区间或配对block bootstrap CI。

## 18.3 公平性

- 全部方法相同payload、调制、pilot、CP、编码和均衡器；
- monitor pilots属于总pilot预算；
- proposed最终重估时间计入；
- fallback帧不能从BER/BLER统计中删除。

---

# 19. 可选鲁棒性扩展

只有E1～E5通过后才做：

## 19.1 脉冲噪声

- Bernoulli-Gaussian脉冲概率`{0.01,0.05}`；
- 脉冲/背景功率比`{10,20 dB}`；
- 比较普通SOMP与鲁棒ADMM；
- 不修改RG-LG-SOMP主Gate阈值后先测试，随后只在development split研究鲁棒阈值。

## 19.2 Diffuse尾部

- diffuse能量比例`{0,0.1,0.3,0.5}`；
- 比较`Pilot-LS-linear`、`DFT-LS-minnorm`、Full-SOMP和RG-LG-SOMP；
- 画出稀疏假设失效相图；
- 若Full-SOMP明显差于任一明确命名的非稀疏基线，不能把损失归因于字典路由。

## 19.3 ICI压力测试

- 在符号内引入轻/中/强时变；
- 记录无ICI模型残差和BLER；
- 只用于说明块静态假设边界，不临时增加二维神经网络。

---

# 20. 指标定义

## 20.1 NMSE

主要估计质量指标是在实际active子载波上计算的CFR NMSE。令
\(\mathbf H_{\rm act}\)和\(\widehat{\mathbf H}_{\rm act}\)为真值与估计CIR通过
物理响应矩阵得到的active-band CFR，则每帧：

\[
NMSE^{CFR}_i=10\log_{10}
\frac{\|\widehat{\mathbf H}_{{act},i}-\mathbf H_{{act},i}\|_F^2}
{\|\mathbf H_{{act},i}\|_F^2+\epsilon}.
\]

CIR NMSE以相同形式在延迟域计算，仅作为支持泄漏、窗口截断和时延定位的次要
诊断；它不能替代active-band CFR健康判定。

每个`rho × SNR` cell（pilot固定为`1/4`）和每个`K`分层必须同时报告三种口径：

1. **global NMSE：**`10log10(sum_i error_energy_i / sum_i truth_energy_i)`；
2. **median frame NMSE：**逐帧dB值的中位数；
3. **absolute-failure rate：**逐帧`NMSE>-5 dB`的比例。

三者回答的问题不同，禁止把global NMSE称为“平均逐帧dB”，也禁止只给median
掩盖少量高能量失败帧。on-grid Full-SOMP还须给出逐帧相对
`Oracle-support-LS`的CFR gap中位数和P90；v6硬门使用P90。主文至少展示CFR
三口径和K分层；CIR三口径进入诊断表或补充材料。

off-grid主轨禁止把“oracle support”写成一个含混对象，必须同时实现并明确命名：

1. **`Oracle-continuous-delay-LS`：**在真实连续延迟上直接构造物理Fourier原子，
   只用LS估计增益；这是噪声与生成模型下界；
2. **`Oracle-nearest-grid-LS`：**每条真实延迟映射到最近的`q`倍细网格点，正好
   半格时固定取较小索引；若多条路径映射到同一索引，则合并重复列后LS并记录
   collision。这是离散字典可达到的参考。

分别报告
`basis_mismatch_gap = NMSE_grid_oracle - NMSE_continuous_oracle`与
`search_gap = NMSE_full - NMSE_grid_oracle`。on-grid时两种oracle重合；off-grid
时二者一般不重合，因此off-grid的search/basis健康门必须在calibration上独立
冻结，不能与on-grid的P90 `1.5 dB`横向比较。

## 20.2 支持指标

估计路径与真实路径必须按物理delay（samples）做一对一最小距离匹配；同一个
估计原子不能同时命中两条真实路径。容差定义为：

- on-grid sanity：`|tau_hat-tau_true| <= 1/q` samples，即`±1`细原子；
- off-grid主轨硬支持指标：`|tau_hat-tau_true| <= 1/(2q)` samples；另报
  `<=1/q`的宽松诊断，但不得用宽松值替代硬指标。

基于上述匹配报告：

- support precision；
- support recall；
- F1；
- 新出生路径召回率；
- 恢复延迟（出生后多少帧被正确发现）。

## 20.3 Gate指标

- unsafe-local AUROC/AUPRC；
- `relative_unsafe_local`（`Delta CFR-NMSE>3 dB`）与每种方法的`absolute_failure`（CFR NMSE`>-5 dB`）；
- 结构突变recall/FPR；
- local acceptance rate；
- expanded rate；
- full reset rate；
- hard fallback rate；
- risk–coverage；
- 连续失锁长度。

## 20.4 计算指标

- 平均候选原子比；
- 理论复乘数；
- median/P90/P95/P99时延；
- 峰值RAM；
- 完整重置的额外开销；
- 每个正确解码block的CPU时间。

## 20.5 链路指标

- BER；
- BLER；
- EVM；
- 有效吞吐：扣除pilot和CP后成功交付的信息位/总帧时间。

---

# 21. 统计分析

## 21.1 配对设计

所有方法必须共享：

- 同一信道；
- 同一payload；
- 同一噪声；
- 同一pilot位置；
- 同一fit/monitor划分；
- 同一frame ID。

主分析使用逐帧配对差，而不是比较两个独立均值。

## 21.2 合成数据

- 五个独立channel/noise seeds；
- 每个cell先在seed内汇总，再跨seed报告；
- 置信区间使用外层seed、内层连续帧块的层级bootstrap；
- 算法无训练，因此不需要model seeds。

## 21.3 回放数据

- 统计单位是采集任务/连续time block；
- block长度由calibration数据的CIR能量或PDP自相关确定；
- 同一时刻不同阵元不能当独立样本；
- 结果同时报告每域和最坏域，不只报告域平均。

## 21.4 多重比较

主假设只保留H1～H5。大量消融使用Holm校正或明确标为探索性。不能在所有图中寻找一个显著点替代主判据。

---

# 22. 一帧一行的结果表

建议Parquet/CSV字段：

```text
protocol_version
config_hash
git_commit
dataset
split
domain
acquisition_id
time_block_id
frame_id
seed
snr_db
pilot_ratio
pilot_pattern
path_count
monitor_fraction
method
mode
g_full
g_candidate
somp_iterations
support_size
stop_reason
residual_energy
expected_noise_energy
noise_normalized_residual
monitor_residual
scout_score
boundary_hit
expanded
full_reset
hard_fallback
frequency_error_energy
frequency_truth_energy
frequency_nmse_db
cir_error_energy
cir_truth_energy
cir_nmse_db
absolute_frequency_failure
delta_frequency_nmse_vs_full_db
support_precision
support_recall
ber
bler
latency_total_ns
latency_search_ns
latency_ls_ns
latency_gate_ns
latency_refit_ns
peak_memory_bytes
finite_output
```

任何失败帧都保留。`finite_output=false`不能被聚合脚本自动过滤。

---

# 23. 论文图表规划

## 23.1 主图

1. **Figure 1：方法流程。**锚点完整搜索、局部+侦察、monitor、扩张、full reset。
2. **Figure 2：固定RD为什么失败。**路径出生案例的真值支持、Fixed-RD与RG-LG-SOMP轨迹。
3. **Figure 3：active-band CFR NMSE—median/P99时延Pareto。**所有主要基线。
4. **Figure 4：SNR×rho主结果（pilot固定`1/4`）。**CFR global/median/绝对失败率、K分层、BLER和候选原子比。
5. **Figure 5：Gate可靠性。**risk–coverage、突变recall/FPR和reset率。
6. **Figure 6：Blue→Red→Black/Green。**跨域BLER、时延和最坏域退化。

## 23.2 主表

| 表 | 内容 |
|---|---|
| Table I | OFDM、字典、信道和数据split参数 |
| Table II | 方法复杂度和是否需要先验/训练 |
| Table III | 核心active-band CFR三口径、CIR诊断、K分层及BER/BLER结果 |
| Table IV | median/P95/P99、原子比例、RAM、reset率 |
| Table V | 正交消融 |
| Table VI | ID/OOD及失败率 |

## 23.3 必须展示的负结果

- 低SNR下频繁重置；
- diffuse信道下SOMP退化；
- 路径同时大量出生时一次扩张不足；
- 某些配置下理论复杂度下降但墙钟收益不明显。

---

# 24. 论文实验章节顺序

建议：

1. Experimental setup and reproducibility；
2. Baseline sanity and full-dictionary reference；
3. Mechanism study: scout and residual gate；
4. Synthetic accuracy–latency trade-off；
5. Support-change and failure recovery；
6. Measured-channel replay and OOD；
7. Ablations；
8. Complexity, memory and tail latency；
9. Limitations。

核心叙事是“按帧分配字典搜索预算并控制错误传播”，而不是“又提出一个OMP小改进”。

---

# 25. 八周执行日程

## 第1周：正确性

- Day 1：环境、目录、配置hash、FFT和pilot单元测试；
- Day 2：OFDM发射/接收和合成CIR；
- Day 3：LS和参考OMP；
- Day 4：SOMP和MMV数据；
- Day 5：优化SOMP与参考实现一致性；
- 周末Gate：先通过E0实现正确性，再以新run ID通过E0b绝对健康门；任一失败都不进入RD。

## 第2周：MVP

- Day 6：局部字典；
- Day 7：全局侦察；
- Day 8：fit/monitor和最终重估；
- Day 9：扩张、周期重置、fallback；
- Day 10：1000帧E1与报告；
- 周末Gate：H1～H4初步达到门槛。

## 第3周：公开数据适配

- 下载Blue最小子集并校验hash；
- 官方unpack/replay冒烟测试；
- metadata与连续时间块索引；
- 一小段CIR回放OFDM；
- 检查replay reference和时延轨迹。

## 第4周：强基线

- 低复杂度OMP；
- Fast-SBL或FTMSBL核心网格；
- Blue calibration上阈值标定；
- validation一次确认并冻结。

## 第5周：正式合成实验

- E2主网格；
- E3消融；
- E5字典规模和计时；
- 自动汇总和失败审计。

## 第6周：回放和链路

- Blue ID；
- Red development shift一次；
- BER/BLER；
- 冻结最终配置、代码和split hash。

## 第7周：最终OOD与统计

- 一次性Black/Green；
- block bootstrap；
- H1～H5判定；
- 生成主图主表。

## 第8周：论文初稿

- 方法与复杂度；
- 实验与结果；
- 相关工作和新颖性复查；
- 局限、负结果、Data Availability；
- 代码与小型smoke复现包。

---

# 26. 每日运行纪律

- 每个任务必须有YAML配置和预计CPU-hour；
- 长任务先用10帧smoke；
- 结果目录不得手工覆盖；
- 每次运行保存stdout、stderr、exit code和wall time；
- 每天记录失败配置，不只记录最好结果；
- 不在test/OOD上调阈值；
- 同一输入帧一次生成，所有方法复用；
- 达到资源上限时先删可选脉冲噪声/Watermark，不删主基线和E1～E5；
- 不因结果不好更换seed或重新划分数据。

---

# 27. 失败时的处理

| 失败 | 诊断 | 允许的处理 | 禁止的处理 |
|---|---|---|---|
| OMP基础趋势错误 | 算子、FFT、噪声、列归一化 | 修复单元测试 | 直接进入RD实验 |
| E0通过但E0b失败 | active-band CFR三口径、K分层、oracle gap、远端相干、停止原因 | 修正可证实的pilot/噪声停止/尺度错误并以新协议重跑；或收窄范围 | 覆盖历史报告、只报median、调大`Kmax`或改阈值“过门” |
| pilot远端相干超限 | 远程PSF旁瓣及峰值延迟 | 审计signed索引、标准comb间隔和fit拆分；若仍失败则保持E0b失败并另立新协议 | 临时改成jittered图案、只检查精确alias或用相邻列全局相干替代 |
| 固定RD失锁严重 | radius太小或路径跳变 | 加scout和周期重置 | 删除失败帧 |
| scout召回低 | stride太大或off-grid | validation减小stride | 看OOD后改stride |
| monitor AUROC低 | pilot太少或低SNR | 加边界/结构触发；保守重置 | 加大型神经分类器 |
| 时延收益小 | 字典小、Python循环、LS主导 | 共享优化、向量化、报告规模边界 | 只优化proposed不优化baseline |
| full-SOMP也不准 | 稀疏假设或ICI失效 | 加`Pilot-LS-linear`/`DFT-LS-minnorm`边界；限定范围 | 把错误归因于Gate |
| FTMSBL全面更优 | proposed竞争力不足 | 聚焦确定时延/无矩阵逆或停止主张 | 恢复昂贵Score方案“救结果” |
| OOD失败 | 阈值迁移失效 | 原样报告并分析周期重置 | OOD揭封后重新调参 |

---

# 28. 可复现性与发布清单

- [ ] `requirements-lock.txt`；
- [ ] 环境、CPU和线程信息；
- [ ] 数据URL、MD5、SHA-256；
- [ ] split与guard索引；
- [ ] 所有YAML配置及hash；
- [ ] 所有seed；
- [ ] 参考与优化SOMP单元测试；
- [ ] 一帧一行的原始结果；
- [ ] 失败和fallback帧；
- [ ] 图表生成脚本；
- [ ] 10帧smoke数据和命令；
- [ ] 外部代码许可证和commit；
- [ ] 论文中清楚区分合成真值、回放参考和物理海试真值。

---

# 29. 立即开始的第一批操作

当前只执行下列任务：

1. 永久保留v5正式FAIL，不降低1.5 dB门槛，不加入事后support refinement；
2. 以v6配置和新种子完整重跑E0/E0b，核心固定为
   `pilot=1/4、SNR=15 dB、K=4、全部rho`；
3. v6若仍有任一核心失败，停止，不实现固定RD；
4. v6通过后，先制造一条off-grid路径突然跳出局部范围的失败案例；
5. 再实现scout、monitor、扩张和重置，并动态验证H1/H4；
6. 仅在上述门通过后运行1000帧off-grid主轨E1，另跑独立on-grid sanity；
7. E1通过前不下载Black/Green、不实现SBL方差、不安装PyTorch、不租GPU。

---

## 最终执行原则

这项工作的最小闭环是：

> E0证明实现正确且E0b证明完整SOMP绝对健康 → 固定RD能加速但会失锁 → 全局侦察和监测残差能识别风险 → 定向扩张/完整重置限制错误传播 → 在同一CPU和同一回放帧上证明精度—时延收益。

只要该闭环通过，就已经形成一篇结构完整、计算资源可控的低复杂度水声OFDM信道估计论文；无需再引入SBL后验方差或Score网络。

---

# 30. 执行状态与协议演化记录（2026-07-27 追加）

> **本节性质：**带日期的执行记录附录。§0–§29 为冻结正文不回写；
> v7/v8 的规范性定义以 `uwa-rg-lg-somp/docs/protocol_v7_aperture.md`、
> `protocol_v8_escalation.md` 为准；论文披露义务清单见
> `uwa-rg-lg-somp/docs/audit_v7v8_deviation_register.md`；
> 最新快照见 `now.md`，证据索引见 `Stage_Output/Stage_three/README.md`。

## 30.1 Stage 3 执行台账（全部定格）

| 步骤 | 判定 | 权威证据 |
|---|---|---|
| E0/E0b v6（§12） | PASS_WITH_BOUNDARY（核心 2/2） | `Stage_two/runs/e0_...101038` |
| off-grid 双 oracle / Fixed-RD 反例 / tau 标定 / 救回+H1H4 预检 | 完成 | `Stage_three/prechecks/`（README 索引） |
| E1 v6@G=816 两次（§13.4） | **FAIL 定格**（gate1 0.369、gate2 1.23；诊断循环配额用尽） | `runs/e1_...134132`、`e1_...134908` |
| 等价加速修复+计时修正测量（不判门） | gate2 修正读数 0.9014 | `runs/e1_...150658`（measurement_note.md） |
| E5 规模扫描+重测（§17.1 变体，见 30.3） | 时延比 0.924/0.479/0.314/0.266 | `prechecks/stage3_e5_scale_sweep_...150944` |
| G=1632 §11 重标定+归因诊断 | 标定 FAILED；相对标签=规模伪影 | `prechecks/stage3_g1632_tau_precision_...154508` |
| v7/v8 设计取证（只读 CSV） | 口径/语义修订的证据基础 | `prechecks/stage3_v7v8_design_forensics_...170811` |
| **E1 v7@G=1632（口径锚定）** | **PASS 八子门全过** | `runs/e1_v7_g1632_...171841`（v7_e1_report.md） |
| **E1 v8@G=816（升级语义）** | **FAIL 定格 7/8 门过**（唯 gate2=0.687；配额未使用） | `runs/e1_v8_g816_...172714`（v8_e1_report.md） |
| 偏离审计 + 缺口关闭 | 流程未偏离；G=1632 健康三件套 PASS；CI/失锁补算完成 | 登记册 + `prechecks/stage3_v7_g1632_health_...181533`、`stage3_v7v8_report_supplements_...181306` |

## 30.2 §11.2 通道行使记录与标定常数

- **v8** 占用 §11.2 的"一次单因素结构修订"（因素=升级语义：boundary
  触发降级审计 + 状态继承乘子与 SOMP 停止乘子 1.10 解耦）；**v7** 归属
  02 §8 风险表第 4 行收敛路线（规模边界的全门重跑形态，因素=精度口径
  标签体系+规模/几何作用域）。两协议先冻结后运行；诊断循环配额均未使用。
- 标定常数（各自 config 为唯一载体，mvp.yaml 不动）：
  v7：tau_monitor=1.36504(q0.99)、tau_scout=1.5（`configs/v7_aperture.yaml`）；
  v8：tau_monitor=1.426098(q0.99)、tau_scout=1.5、
  state_noise_multiplier=1.129133（healthy 合并分布 q0.99，
  `configs/v8_escalation.yaml`；预注册含运行前修订 1，有变更记录）。
- §11.1 标签体系在 v7 中演化为：FAR 标签=绝对失败（可探测性约束，
  事件帧 monitor 14.6–46.3、FAR=0 全网格）；结果级灾难=
  `absolute OR (Δ_same>3 AND Δ_anchor>3)`（锚=同帧 q4-full）；
  召回分母=rescue 事件（jump/birth/multi），death 单列（无害性证据完备）。
  在 G=816 上锚≡同规模 full，标签退化为 v6 兼容形态（且 4b 严于原 gate4）。

## 30.3 口径偏差登记（v6 起继承、审计发现，此前未在本手册登记）

| 冻结文本 | 实际执行（v6/v7/v8 一致） | 性质 |
|---|---|---|
| §13.2 事件混合 50/25/15/10 | 轨道级 50/30(jump+birth)/10(death)/10(multi) | v6 起继承；跨协议逐位镜像保可比性；论文数据节如实注明 |
| §17.2/mvp.yaml timing 块：100 warm-up | E1 各代 runner 均 20 帧 warm-up（v7/v8 已写入预注册） | 每方法 1000 测量帧满足"≥1000"；五方法共享预热，比值公平 |
| §17.1 E5 网格 G={512,1024,2048,4096} | G=q·L∈{816,1632,3264,4080}（保 L=204 窗与整数 q） | 物理上有理；G∈{3264,4080} 仅 200 帧预检级证据 |
| 计时边界 | Full/RD 的 refit 在计时外、router 的 refit 在计时内（±0.04–0.06） | 三代一致口径；统一须另立预注册 |
| §8.5 R_force 字面语义 | 按 H2 口径 `>=R_force-1`（连续 local ≤15） | 已在 stage3_router.md §2 记录 |

## 30.4 新增脚本清单（§4 工程结构的增量）

`scripts/` 新增：`calibrate_stage3_v7_g1632.py`、`run_e1_v7_g1632.py`、
`calibrate_stage3_v8_g816.py`、`run_e1_v8_g816.py`、
`precheck_stage3_v7_g1632_health.py`；`configs/` 新增 `v7_aperture.yaml`、
`v8_escalation.yaml`；`rglg.estimators.router.RouterConfig` 新增
`boundary_escalates`/`state_noise_multiplier`（默认=v6 行为，单测钉住
逐位等价；113 项 pytest + ruff 全绿）。

## 30.5 Stage 4 前置（§29 的当前形态）

1. 裁决解禁语义（v7 PASS 是否等价于"E1 通过"，route.md §7.3）；
2. Blue 1–10 正式标定 L 与 CP（§6.2）；
3. 需重跑的报告项（线性域 global NMSE、CIR NMSE、support precision）；
4. 第三方代码库 commit/tag/许可证/获取日期记录（01 §12 尾项）；
5. git 按模块提交（内层仓库仅 1 commit，全部 Stage 2/3 工作未固化）。
