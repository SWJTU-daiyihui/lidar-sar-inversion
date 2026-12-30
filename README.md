# lidar-sar-inversion

面向森林资源定量遥感与空间误差传播分析的**机载 LiDAR 真值驱动多时相 Sentinel-1 SAR（$\sigma^0$）+ Sentinel-2 多光谱跨模态森林地上生物量（AGB）反演与像元级空间不确定性估计**开源工程库。

![Multi-Temporal S1+S2 Forest AGB Inversion and Spatial Uncertainty](assets/agb_inversion_and_uncertainty_quad.png)

---

## 一、设计目标与核心工程特性

1. **零信息泄漏的多时相雷达-光学时空管线与受控云退化模拟（`agb_inversion.data`）**
   - 原生对接 NeurIPS 2023 公开森林生物量基准集 **`BioMassters`**（12 个水文月度序列、`10 m` 空间分辨率 `256×256` 切片：输入为 Sentinel-1 升降轨双极化后向散射系数 $\sigma^0_{\text{VV}}, \sigma^0_{\text{VH}}$ dB 序列与 Sentinel-2 L2A 10 波段地表反射率 + 云概率 `CLP` 序列；真值为芬兰国家土地测量局 NLS 机载激光雷达 ALS 标定的森林地上生物量 AGB，单位 `Mg/ha`）。
   - **`TrainOnlyNormalizer`**：采用双精度流式统计，**严格仅在训练集有效未掩膜像元**（剔除 Sentinel-1 缺测轨道哨兵值 `-9999 dB` 与 Sentinel-2 缺测冬季帧/高云帧）上拟合各通道均值与标准差，并将归一化统计量直接嵌入模型权重文件，从根源杜绝验证/测试集特征分布泄漏。
   - **显式高云帧剔除与 `ControlledCloudDegradationSimulator`**：结合帧级云覆盖率门限与像元级 `CLP` 掩膜，并提供确定性多尺度空间相关云团 + 整轨失锁退化模拟器（遮挡率 $p \in [0\%, 100\%]$ 严格单调受控），用于定量压测连续阴雨/极夜光学失效条件下主动微波 SAR 的全天候补盲能力。

2. **全掩膜零 `NaN` 安全的双流时序注意力与可靠性门控跨模态融合（`agb_inversion.models`）**
   - **`MaskedTemporalAttention`**：引入年际物候位置编码（9 月至次年 8 月冻融与生长季周期），在全分辨率提取单月 $3\times 3$ 空间冠层纹理抑制 SAR 相干斑噪声的同时，在降采样特征域执行多头时序自注意力；针对 `100%` 全云遮挡或模态缺失导致整条时间序列全掩膜的极端工况，在前向与反向计算图中实现严格零 `NaN` 安全的 `safe_masked_softmax`。
   - **`CrossModalAGBFusionNet`**：将像元级 SAR 有效观测率 $r_{\text{s1}}(x,y)$、光学晴空观测率 $r_{\text{s2}}(x,y)$ 与平均晴空置信度显式注入门控网络，动态学习光学权重门控 $g(x,y) \in [0, 1]$。当光学序列完好时融合红边/短波红外与双极化微波后向散射；当光学遭受重度云遮挡乃至 `100%` 失锁（$r_{\text{s2}} = 0$）时，门控自动平滑收敛至 `0.00`，无偏回退至全天候 Sentinel-1 SAR 分支。

3. **测绘级双范式空间不确定性传播与校准评价（`agb_inversion.uncertainty`）**
   - 同时构建**参数化异方差高斯负对数似然头（Heteroscedastic Gaussian NLL）**与**非参数化单调非交叉分位数回归头（Pinball Loss: $q_{10} / q_{50} / q_{90}$）**：
     - 异方差高斯头联合预测非负生物量均值 $\hat{\mu}(x,y) \ge 0$ 与对数方差 $\log \hat{\sigma}^2(x,y)$，推导像元级 `80%` 置信区间 $[\max(0, \hat{\mu} - 1.2816\hat{\sigma}),\, \hat{\mu} + 1.2816\hat{\sigma}]$；
     - 分位数头通过光滑增量参数化严格保证 $0 \le \hat{q}_{10}(x,y) \le \hat{q}_{50}(x,y) \le \hat{q}_{90}(x,y)$（交叉违约率恒为 `0.0%`），直接输出非对称 `80%` 预测区间宽度 $\hat{q}_{90} - \hat{q}_{10}$。
   - 支持**严格仅在验证集（Validation-Only）**上拟合共形/尺度校准因子（绝不触碰测试集），完整输出 `RMSE (Mg/ha)`、`MAE`、$R^2$、相对误差、生物量分级饱和诊断表、`80%` 预测区间经验覆盖率 **`PICP`**、平均区间宽度 **`MPIW`**、期望归一化校准误差 **`ENCE`** 及 10 分位箱不确定性-真实残差校准曲线。

---

## 二、跨模态反演与不确定性传播架构

```mermaid
flowchart LR
    S1["Sentinel-1 C-Band SAR (12×4)<br/>升降轨 VV / VH σ⁰ (dB) + 缺测轨道掩膜"] --> T1["SAR 空间抑斑与掩膜时序注意力<br/>冻融/介电物候编码 (零 NaN 安全)"]
    S2["Sentinel-2 MSI L2A (12×11)<br/>B2–B12 反射率 + CLP 云概率掩膜"] --> CM["显式高云帧剔除 &<br/>受控云遮挡退化模拟 (0%–100%)"]
    CM --> T2["光学空间纹理与掩膜时序注意力<br/>生长季红边/SWIR 物候聚合"]
    T1 --> GF["可靠性门控跨模态融合 (g ∈ [0,1])<br/>显式条件化晴空观测率 r_s1, r_s2"]
    T2 --> GF
    GF --> UNet["3 级多尺度空间上下文残差解码器<br/>林分冠层结构聚合 (10 m GSD)"]
    UNet --> H1["异方差高斯不确定性头 (NLL)<br/>预测均值 μ 与像元级标准差 σ"]
    UNet --> H2["单调非交叉分位数头 (Pinball)<br/>严格满足 0 ≤ q10 ≤ q50 ≤ q90"]
    H1 --> CAL["仅验证集尺度校准 & 测绘精度评价<br/>RMSE / R² / PICP₈₀ / MPIW₈₀ / ENCE"]
    H2 --> CAL
```

---

## 三、公开基准实测结果（`BioMassters-100` 严格无重叠划分）

### 数据集规模与实验环境说明

- **公开数据分片与严格零重叠划分**：实验采用 [`robmarkcole/BioMassters-100`](https://huggingface.co/datasets/robmarkcole/BioMassters-100)（自 NeurIPS 2023 `BioMassters` 官方原始 GeoTIFF 逐字节抽取并按 Sentinel-2 缺测月数分层抽样，SHA-256: `49217bff0f803ab1f9b31e336ad8ef2c9c23a1a093d1e8382af5dfdb1fffb70a`），共 `100` 幅 `256×256`（`2.56 km × 2.56 km`，`10 m` 分辨率）多时相切片，总覆盖面积 `65,536 ha`（`6,553,600` 个机载 LiDAR 标定像元）。本工程将官方 `76` 幅训练切片按缺测月数分层划分为 **`60` 幅训练集**（`3,932,160` 像元 / `39,321.6 ha`）与 **`16` 幅独立验证集**（`1,048,576` 像元 / `10,485.76 ha`），并将官方 **`24` 幅测试切片**（`1,572,864` 像元 / `15,728.64 ha`）完全隔离作为最终盲测集，三者 `chip_id` 交集严格为空（见 [benchmarks/split_manifest.json](benchmarks/split_manifest.json)）。
- **训练协议与硬件记录**：三组模型统一采用相同参数规模（`base_channels=32`，`1,158,087` 参数）、优化超参数（`40` 轮，`128×128` 随机裁剪 × 每轮 4 次采样，梯度累积等效批大小 `8`，初始学习率 `1.5e-3`，前 3 轮固定方差预热后联合优化异方差高斯 $\beta$-NLL 与分位数 Pinball Loss）。实测脚本兼容 Colab T4 云端一键运行（[scripts/train_and_ablate_colab.py](scripts/train_and_ablate_colab.py)）；本次提交的基准 JSON 在 Colab 免费层 T4 配额受限（`0.00 CU / HTTP 503`）情况下于本地 **`NVIDIA GeForce RTX 4050 Laptop GPU`（`6.0 GB VRAM`，PyTorch `2.7.1+cu118`，`BF16` 混合精度，峰值显存仅 `658.4–675.9 MB`）** 完整实跑生成，硬件元数据已如实写入 [benchmarks/ablation_metrics.json](benchmarks/ablation_metrics.json)。

### 3.1 三组跨模态消融与双不确定性头盲测对比（`24` 幅测试切片，`1,572,864` 像元）

| 对照模型（参数量 `1.16M`） | 高斯头 `RMSE` (`Mg/ha`) | 高斯头 `MAE` (`Mg/ha`) | 决定系数 $R^2$ | 高斯 `80% PICP` (未校准) | 高斯 `MPIW₈₀` (`Mg/ha`) | 残差相关性 Spearman $r$ | 分位数 `q50 RMSE` / `MAE` | 分位数 `80% PICP` | 分位数交叉违约率 | 单景推理耗时 (`256×256×12`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **(A) `S1-SAR Only`**（纯主动微波基线） | `48.21` | `27.35` | `0.5540` | **`80.15%`** (`84.03%`) | `72.73` | `0.7563` | `48.45` / `26.61` | `81.02%` | `0.00%` | `51.88 ms` |
| **(B) `S2-Optical Only`**（纯多光谱基线） | `43.96` | `24.87` | `0.6292` | `84.38%` (`85.45%`) | `72.13` | `0.7309` | `43.72` / `23.71` | `81.13%` | `0.00%` | `49.23 ms` |
| **(C) `S1 + S2 Cross-Modal Fusion`** | **`40.92`** | **`22.12`** | **`0.6786`** | **`82.03%`** (`85.41%`) | **`61.17`** | **`0.7691`** | **`41.09`** / **`21.28`** | `77.16%` | **`0.00%`** | **`46.73 ms`** |

- 在原生测试集条件下，跨模态融合模型相比纯 SAR 基线将 `RMSE` 降低 **`7.28 Mg/ha`（`-15.1%`）**，相比纯光学基线降低 **`3.03 Mg/ha`（`-6.9%`）**，$R^2$ 提升至 **`0.6786`**。
- 在不确定性质量上，跨模态融合不仅使像元级预测标准差 $\hat{\sigma}$ 与真实绝对残差 $|y - \hat{\mu}|$ 达到 **`0.7691` 的 Spearman 等级相关**（10 分位箱单调相关系数达 `1.000`），还将达到约 `82%` 经验覆盖率所需的 `80%` 置信区间平均宽度（`MPIW₈₀`）从单模态的 `72.13–72.73 Mg/ha` 显著收窄至 **`61.17 Mg/ha`（收窄 `15.2%`）**。

### 3.2 受控云遮挡退化测试：光学失效下的主动微波补盲与不确定性自适应扩张

在盲测集原生云掩膜（初始有效晴空像元占比 `80.42%`）基础上，通过 `ControlledCloudDegradationSimulator` 施加 `0% → 100%` 额外多尺度云团遮挡与整轨失锁（完整记录见 [benchmarks/cloud_degradation_curve.json](benchmarks/cloud_degradation_curve.json)）：

| 附加云遮挡率 | 剩余有效光学晴空占比 | `(A) S1-Only` `RMSE` | `(B) S2-Only` `RMSE` ($R^2$) | `(C) S1+S2 Fusion` `RMSE` ($R^2$) | 融合相对纯光学 `RMSE` 增益 | 融合光学门控均值 $\bar{g}$ | 融合预测 $\bar{\sigma}$ / `MPIW₈₀` (`Mg/ha`) | 融合经验覆盖率 `PICP₈₀` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0%`（原生观测）** | `80.42%` | `48.21` | `43.96` (`0.6292`) | **`40.92`** (`0.6786`) | `-3.03 Mg/ha` | `0.491` | `25.01` / `61.17` | `82.03%` |
| **`25%`** | `60.30%` | `48.21` | `49.48` (`0.5302`) | **`41.51`** (`0.6693`) | `-7.96 Mg/ha` | `0.477` | `25.63` / `62.56` | `82.14%` |
| **`50%`** | `40.21%` | `48.21` | `56.16` (`0.3947`) | **`42.49`** (`0.6535`) | `-13.67 Mg/ha` | `0.462` | `26.37` / `64.35` | `82.50%` |
| **`75%`（重度云雨）** | `20.10%` | `48.21` | `62.78` (`0.2438`) | **`43.99`** (`0.6287`) | **`-18.79 Mg/ha`** | `0.442` | `27.29` / `66.73` | `82.19%` |
| **`90%`（极重度遮挡）** | `8.04%` | `48.21` | `68.04` (`0.1117`) | **`45.91`** (`0.5955`) | **`-22.13 Mg/ha`** | `0.349` | `28.86` / `70.66` | `82.13%` |
| **`100%`（光学全盲）** | `0.00%` | `48.21` | `72.68` (`-0.0136`) | **`49.12`** (`0.5371`) | **`-23.56 Mg/ha`** | **`0.000`** | **`32.47` / `78.94`** | **`82.24%`** |

- **全天候补盲稳健性**：当附加云遮挡升至 `75%` 时，纯光学模型 `RMSE` 恶化至 `62.78 Mg/ha`（恶化 `+42.8%`），而跨模态融合模型仍保持 **`43.99 Mg/ha`**，与无附加云时的纯光学模型（`43.96 Mg/ha`）持平；在 `100%` 光学完全失锁极端条件下，纯光学退化至常数均值猜测水平（$R^2 = -0.0136$），而融合门控自动归零（$\bar{g} = 0.000$），平稳回退至 C 波段 SAR 反演能力（`RMSE = 49.12 Mg/ha`，领先纯光学 **`23.56 Mg/ha`**）。
- **不确定性自感知扩张**：随着光学有效帧从 `80.42%` 降至 `0.00%`，融合网络自动将预测标准差均值 $\bar{\sigma}$ 从 `25.01 Mg/ha` 放大至 `32.47 Mg/ha`（`MPIW₈₀` 从 `61.17` 扩展至 `78.94 Mg/ha`），使 `80%` 预测区间经验覆盖率 **`PICP₈₀` 在全遮挡区间始终稳定维持在 `82.03%–82.50%`**，未发生纯光学模型在重云区的置信区间失准坍塌（`PICP₈₀` 跌至 `54.22%`）。

### 3.3 C 波段 SAR 高生物量饱和物理边界诊断

按机载 LiDAR 真值生物量区间对盲测集 `1,572,864` 像元进行分层误差审计（见 `ablation_metrics.json` 中 `c_band_sar_saturation_table`）：

| LiDAR 真值生物量区间 (`Mg/ha`) | 测试集像元数 | 像元占比 | `S1-Only` `RMSE` / `Bias` (`Mg/ha`) | `S2-Only` `RMSE` / `Bias` (`Mg/ha`) | `S1+S2 Fusion` `RMSE` / `Bias` (`Mg/ha`) | 融合相对纯 SAR `RMSE` 改善 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0 – 50`**（林窗/幼龄林/稀疏林） | `890,289` | `56.60%` | `30.86` / `+13.55` | `27.11` / `+12.09` | **`22.58`** / `+10.18` | **`-8.27 Mg/ha`** |
| **`50 – 100`**（中低蓄积北方针叶林） | `348,958` | `22.19%` | `37.81` / `+6.23` | `34.26` / `+7.87` | **`30.96`** / `+8.88` | **`-6.85 Mg/ha`** |
| **`100 – 150`**（中等郁闭成熟林） | `177,007` | `11.25%` | `45.31` / `-11.92` | `45.74` / `-1.25` | **`39.91`** / `-3.54` | **`-5.40 Mg/ha`** |
| **`150 – 250`**（C 波段体散射饱和过渡带） | `115,917` | `7.37%` | `68.46` / **`-47.38`** | `60.79` / `-25.59` | **`57.67`** / `-30.18` | **`-10.80 Mg/ha`** |
| **`≥ 250`**（高蓄积密林深饱和区） | `40,693` | `2.59%` | `185.62` / **`-145.25`** | `170.05` / `-120.00` | **`170.15`** / `-122.78` | **`-15.47 Mg/ha`** |

> **定量遥感物理边界说明**：Sentinel-1 搭载 C 波段 SAR（中心频率 `5.405 GHz`，波长 $\lambda \approx 5.6\text{ cm}$），微波信号主要与针叶/小枝冠层上层发生体散射，穿透深度有限。实测表明：在 `100–150 Mg/ha` 以上，纯 C 波段 SAR 开始出现显著负向低估；进入 `150–250 Mg/ha` 区间后，纯 SAR 系统性低估偏差达 `-47.38 Mg/ha`，融合多时相 Sentinel-2 红边（`B5–B7`）与短波红外（`B11–B12`）冠层生化/阴影纹理特征后可将 `RMSE` 显著削减 **`10.80 Mg/ha`**。而在 **`≥ 250 Mg/ha`**（占测试集 `2.59%`）的高蓄积密闭林分中，C 波段后向散射 $\sigma^0$ 与被动光学冠层反射率均趋于物理饱和（系统性低估约 `-120 ~ -145 Mg/ha`），同时本模型在该区间输出显著升高的像元级不确定性 $\hat{\sigma}$ 以忠实反映反演可信边界；突破 `>250 Mg/ha` 极高生物量反演上限需引入长波长 L/P 波段 SAR（如 ALOS-2/4 PALSAR、NISAR、ESA BIOMASS）或星载激光雷达（GEDI）协同约束。

---

## 四、快速开始

### 1. 安装

```bash
pip install -e .
```

### 2. 免外部数据集 `< 5 秒` 一键体验

无需下载 `BioMassters` 原始影像（若本地存在 `weights/s1_s2_fusion_best.pt` 将自动挂载实训权重核验，否则执行随机初始化网络端到端校验），1 秒内完成合成北方森林多时相 SAR + 光学特征、仅训练集归一化、`0% / 75% / 100%` 云遮挡门控切换以及异方差高斯 / 分位数 `80%` 置信区间评测：

```bash
python demo.py
```

### 3. 命令行推理与基准评测（`agb-invert`）

```bash
# 对单景 BioMassters 多时相切片执行反演，导出预测均值 μ、不确定性 σ、q10/q50/q90 GeoTIFF 与 JSON 摘要
agb-invert infer-chip \
  --data-root /path/to/BioMassters-100 \
  --chip-id de3bd478 \
  --checkpoint weights/s1_s2_fusion_best.pt \
  --out-dir outputs/de3bd478_pred

# 在测试集上执行指定云遮挡率（例如 75% 重云）定量评测
agb-invert evaluate \
  --data-root /path/to/BioMassters-100 \
  --checkpoint weights/s1_s2_fusion_best.pt \
  --cloud-rate 0.75 \
  --out-json outputs/eval_cloud75.json
```

### 4. 运行全套本地单元测试（26 项）

涵盖双精度 `gradcheck` 数值梯度核验（异方差高斯 NLL 与 Pinball Loss）、`TrainOnlyNormalizer` 零泄漏审计、云遮挡模拟器单调性、`PICP` 与校准曲线指标、`100%` 模态缺失零 `NaN` 前向/反向鲁棒性及 CLI / `demo.py` 集成测试：

```bash
python -m unittest discover -s tests -v
```

### 5. 云端 Colab GPU / 本地 CUDA 完整三组消融复现

```bash
python scripts/train_and_ablate_colab.py \
  --data-root /content/data \
  --out-dir /content/agb_outputs \
  --epochs 40 \
  --batch-size 2 \
  --grad-accum-steps 4 \
  --eval-batch-size 1 \
  --crop-size 128 \
  --crops-per-chip 4 \
  --base-channels 32 \
  --low-ram
```

---

## 五、目录结构

```text
lidar-sar-inversion/
├── src/agb_inversion/
│   ├── data/            # 传感器物理常量、TrainOnlyNormalizer、光学高云掩膜、受控云退化模拟器与 BioMassters 加载器
│   ├── models/          # 全掩膜零 NaN 安全的双流物候时序注意力与可靠性门控 SAR/光学跨模态融合网络
│   ├── uncertainty/     # 异方差高斯 NLL、单调非交叉分位数 Pinball Loss、PICP/MPIW/ENCE 及分层饱和诊断指标
│   ├── engine/          # 混合精度训练、云遮挡/模态失锁增强、仅验证集尺度校准器与 6 级云退化扫描评测器
│   └── cli.py           # `agb-invert` 命令行工具（demo / evaluate / infer-chip）
├── scripts/
│   ├── train_and_ablate_colab.py  # BioMassters-100 SHA-256 校验拉取、三组消融实训与云遮挡压测主入口
│   └── render_quad_figure.py      # 300 DPI 四联科研可视化出图脚本
├── benchmarks/          # 无重叠 60/16/24 划分清单、三组消融与分层饱和 JSON、6 级云遮挡退化曲线与训练历史
├── assets/              # 300 DPI 四联实测成果图（LiDAR 真值对比 + 空间不确定性 σ + 云退化曲线 + 散点与校准图）
├── weights/             # 实训最优模型权重说明（二进制 *.pt 已由 .gitignore 忽略追踪）
├── tests/               # 26 项单元与端到端鲁棒性集成测试
└── demo.py              # 免外部数据集 < 5 秒一键体验脚本
```

---

## 六、开源许可与数据致谢

- 本仓库源代码采用 [MIT License](LICENSE) 开源。
- 实验基准数据来源于 NeurIPS 2023 Datasets and Benchmarks 论文发布的 **`BioMassters`** 数据集（Nascetti et al., *BioMassters: A Benchmark Dataset for Forest Biomass Estimation using Multi-modal Satellite Time-series*, NeurIPS 2023）及其确定性 100 切片公开子集 [`robmarkcole/BioMassters-100`](https://huggingface.co/datasets/robmarkcole/BioMassters-100)，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可协议。
