
# Introduction

AutoMining 项目意在依据音频本身包含风格线索——频谱能量分布、节奏结构、音色纹理等，将这些线索转成可计算的向量表示，并通过聚类的方法对歌曲实现依据风格的分类。

具体做法是音频统一预处理并提取梅尔频谱，再用 AST（Audio Spectrogram Transformer）抽取高层 embedding，最后通过降维可视化与聚类，把歌曲自动分成若干“风格簇”，用于风格探索、批量归档、相似歌曲检索等任务。

本项目提供一条端到端的“音频挖掘”流水线：

- 从 MP3 中抽取元数据（metadata）并落盘为 CSV
- 将音频统一到单声道 + 固定采样率后提取梅尔频谱（Mel-Spectrogram），保存为 `.pt`
- 基于 AST（Audio Spectrogram Transformer）从梅尔频谱中抽取 embedding
- 对 embedding 做标准化、UMAP 降到 2D 并可视化，再用 HDBSCAN 进行聚类

项目目录（关键文件）：

- `scripts/extract_metadata.py`：遍历 `DATA_DIR`，抽取 MP3 元信息到 `META_DIR`
- `pipeline/preprocess.py`：预处理 + 梅尔频谱提取，输出到 `PROCESSED_DIR`
- `pipeline/process.py`：AST embedding + UMAP + HDBSCAN，输出到 `OUTPUT_DIR`
- `config.py`：采样率、梅尔频谱参数、归一化统计量、AST 模型与推理加速开关

依赖安装：

```bash
pip install -r requirements.txt
```

运行前准备（`.env`）：

在项目根目录创建 `.env`，至少包含以下路径（均为目录）：

```bash
DATA_DIR=E:/path/to/mp3_dataset
META_DIR=E:/path/to/metadata_csv
PROCESSED_DIR=E:/path/to/processed_mel_pt
OUTPUT_DIR=E:/path/to/outputs
```

推荐运行顺序：

```bash
# 1) 抽取元数据（生成与 MP3 同路径结构的 .csv）
python scripts/extract_metadata.py

# 2) 预处理与梅尔频谱落盘（生成 .pt）
python -m pipeline.preprocess

# 3) embedding + 降维 + 聚类（生成 output）
python -m pipeline.process

```


# Method

## 预处理

这一步对应 `scripts/extract_metadata.py` 与 `pipeline/preprocess.py`，核心目标是把“格式各异的 MP3”统一成可直接喂给模型的频谱特征。

1. 元数据抽取（`META_DIR`）
	- 使用 `mutagen` 读取 MP3 的 `audio.info` 与标签（tags）
	- 将所有键值对写入同名 `.csv`（列为 `field,value`），并保持与 `DATA_DIR` 相同的相对路径结构

2. 文件过滤
	- 预处理阶段会读取对应的 metadata CSV
	- 若 `info.sketchy`（或兼容字段 `info_sketchy`）不是严格的 `False`，则跳过该文件

3. 音频读取与基础清洗
	- 通过 `librosa.load(sr=None, mono=False)` 读取原始采样率的波形（避免部分环境下 `torchaudio.load` 的额外依赖问题）
	- 进行峰值归一化（peak normalization），让振幅范围更稳定
	- 若为多声道，取各声道平均合并为单声道

4. 重采样（对齐到 `config.sample_rate`）
	- 从 metadata 的 `info.sample_rate`（或兼容字段）/ 实际读取采样率中确定源采样率
	- 若与目标采样率不同，使用 `torchaudio.functional.resample` 重采样
	- `config.py` 参数说明：
	  - `sample_rate`：目标采样率（Hz）。预处理会将所有音频重采样到该值，确保后续梅尔频谱与模型输入在时间轴尺度上一致。当前默认：`16000`。

5. 梅尔频谱提取与归一化（输出 `.pt`）
	- 采用 `torchaudio.transforms.MelSpectrogram` 提取梅尔频谱，参数全部由 `config.py` 控制
	- 对频谱取对数：`log(mel + 1e-6)`
	- 使用固定的全局均值方差做标准化：
	  $$x' = \frac{x-\mu}{\sigma}$$
	  其中 `mu=config.feature_mean`，`sigma=config.feature_std`
	- 将张量保存到 `PROCESSED_DIR`，文件名与原 MP3 对齐，后缀为 `.pt`

`config.py` 中与梅尔频谱/归一化相关的全部参数如下（均在预处理阶段生效）：

| 参数 | 作用 | 对结果的影响（直观理解） | 当前默认值 |
|---|---|---|---|
| `n_fft` | STFT 的 FFT 点数 | 越大频率分辨率更高，但计算更重 | `1024` |
| `win_length` | 窗长（样本点数） | 控制每帧覆盖的时间长度 | `1024` |
| `hop_length` | 帧移（样本点数） | 越小时间分辨率更高、序列更长 | `160` |
| `n_mels` | Mel 滤波器数量 | 决定梅尔谱“高度”（mel 维度） | `128` |
| `f_min` | 最低频率（Hz） | 低于该频率的能量被忽略 | `50.0` |
| `f_max` | 最高频率（Hz） | 高于该频率的能量被忽略（不应超过 Nyquist） | `8000.0` |
| `power` | 功率谱指数 | `2.0` 表示功率谱（幅度平方） | `2.0` |
| `feature_mean` | 归一化均值 $\mu$ | 频谱整体平移（用于全局标准化） | `-4.26` |
| `feature_std` | 归一化标准差 $\sigma$ | 频谱整体缩放；不可为 0 | `4.57` |


## 音频特征提取

这一步对应 `pipeline/process.py`，目标是把每个 `.pt` 梅尔频谱变成可聚类的向量表示。

1. 固定长度对齐（`(1, 128, length)` → `(1, 128, 1024)`）
	- 若 `length < 1024`：在末尾补零到 1024
	- 若 `length > 1024`：用滑动窗口在 $O(length)$ 时间内找到“能量最大”的窗口并截取
	  - 能量近似为窗口内振幅平方和

2. AST 模型加载与推理
	- 模型名与来源由 `config.MODEL_NAME`、`config.MODEL_SOURCE` 控制
	  - `MODEL_SOURCE="huggingface"`：直接 `from_pretrained(MODEL_NAME)`
	  - `MODEL_SOURCE="modelscope"`：先 `snapshot_download` 再 `from_pretrained(本地目录)`
	- 仅调用 AST backbone 获取 Transformer Encoder 输出（`last_hidden_state`）
	- 若 `config.USE_BF16=True` 且在 CUDA 上运行，则开启 BF16 autocast 加速
	
	- `USE_BF16`：是否在 GPU（CUDA）上启用 BF16 自动混合精度推理。

3. 向量构建（两种视角）
	- 对每个样本的 encoder 输出（期望形状为 `(1, 1214, 768)`）：
	  - 全局向量 A：取 `Tensor[:, 0, :]`（相当于 CLS/global token）得到 `(1, 768)`
	  - 池化向量 B：对 `dim=1` 求均值（global average pooling）得到 `(1, 768)`
	- 汇总所有样本形成两个矩阵：
	  - `A_matrix`：`(N, 768)`
	  - `B_matrix`：`(N, 768)`


## 降采样

这里的“降采样”指特征空间的降维（dimensionality reduction），对应 `pipeline/process.py` 中的 UMAP 流程。

1. 标准化
	- 对 `A_matrix` 和 `B_matrix` 分别使用 `StandardScaler().fit_transform()`

2. UMAP 降到二维
	- 分别对标准化后的矩阵做 UMAP：输出 `A_2d` 与 `B_2d`，形状均为 `(N, 2)`
	- 生成不带聚类标签的散点图，直观查看分布


## 聚类

聚类对应 `pipeline/process.py` 中的 HDBSCAN 与结果保存/可视化。

1. HDBSCAN 聚类
	- 分别对标准化后的 `A_matrix` 与 `B_matrix` 做 HDBSCAN，得到 `A_labels` 与 `B_labels`

2. 结果可视化与落盘
	- 生成 2x2 总览图（UMAP 分布 + HDBSCAN 着色结果），保存为：`OUTPUT_DIR/umap_hdbscan_overview.png`
	- 保存中间产物：
	  - `global_umap_2d.npy` / `pooled_umap_2d.npy`
	  - `global_hdbscan_labels.npy` / `pooled_hdbscan_labels.npy`
	- 保存可读表格：
	  - `global_umap_hdbscan.csv`、`pooled_umap_hdbscan.csv`
	- 保存按歌曲名分组的聚类 JSON：
	  - `song_clusters.json`


# Experiments

### 实验结果

在本次实验数据集上，UMAP 降维散点图和 HDBSCAN 聚类结果如下图所示，其中 A 组是仅采用 Embedding 向量全局特征进行降采样的结果，B 组是对全部 Embedding 向量池化后降采样的结果：

<img src="E:\学习\研究生课\数据挖掘及应用\数据\umap_hdbscan_overview.png" width="1000" alt="UMAP+HDBSCAN 总览">

### 聚类效果分析（来自 AI）

- **簇 "1"（在 pooled 中为 "0"）—— 标签：年轻化 / 抖音神曲 / 偶像粉丝**
  - **特征**：包含了大量 SNH48（12首）、TFBOYS、白小白、汪苏泷等新生代/偶像歌手；同时充斥着大量带“DJ”后缀的下沉市场热歌（黑桃A DJ、求佛 DJ）；以及近年来流行的影视/动画流行曲。
  - **受众**：偏向 00后/90后、短视频重度用户或饭圈用户。
- **簇 "2"（在 pooled 中为 "1"）—— 标签：80/90年代怀旧 / 经典ACG / 电视金曲**
  - **特征**：包含了小虎队、凤飞飞、高胜美、黄安等 80-90 年代华语流行及经典电视剧主题曲（如《千年等一回》、《包青天》）；奇妙的是，它还包含了部分日本经典动漫原声（名侦探柯南）和声优歌曲（花澤香菜）。
  - **受众**：偏向 80后/90初，这可能代表了某一代互联网用户（如早期的贴吧、B站用户）的集体情怀回忆。
- **簇 "-1"（噪声簇）—— 标签：长尾 / 垂直小众 / 无法归类**
  - **特征**：极其大杂烩。包含了儿歌（牛奶歌、小红帽）、主旋律/军旅（长江之歌、弹起我心爱的土琵琶）、美声/老艺术家（廖昌永、徐小凤）、古典/纯音乐（天鹅湖、致爱丽丝）、游戏古早BGM（魂斗罗、马戏团）。
  - **原因**：这些歌曲受众极度垂直或过于分散，在多维空间中没有形成足够密集的群体，因此被算法判定为离群点。

总体来说，**聚类效果处于“能捕捉到宏观人群特征，但颗粒度较粗”的水平。**

## Discussion

- 本项目在数据预处理中，为了保证歌曲长度一致且符合 AST 要求，直接截取平局能量最大的一段作为该数据的代表进行特征提取，因此最终的聚类结果不能反应整首歌曲的特征，只能反应某一段 “高潮” 区域的特征。可选的解决方案是对整首歌曲进行切片并分别进行 Embedding 和降采样，对每首歌得到一份特征 -- 时间的高维矩阵后进行聚类。

- 本项目在聚类簇的设置上采用 auto 策略，因此算法自动设置了聚类簇数为 2 的聚类模式。导致有非常多的歌曲，例如红歌、儿歌和古典音乐被分类为了噪声。后续可以考虑手动设置簇的数量来约束聚类以提高聚类颗粒度。

- 池化组相比全局特征组在聚类效果和泛化性上表现更为优秀。注意到池化组相比全局特征组缺少了一个拥有 5 个元素的微型簇，推测可能的原因是池化组通过池化将小样本的簇视为噪声并排除，维护了整个系统的泛化性。

