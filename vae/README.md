# VAE：变分自编码器

用 PyTorch 从零实现的 VAE，默认在 CelebA 人脸数据集上训练。代码里有详细的中文注释，适合对照着原理学习。

- 原理推导（配套笔记）：[VAE 从零开始](https://icnm1n4zuu9q.feishu.cn/wiki/RKMjwCN1ziqRbXke8oOcqSvcnBh)
- 所在仓库：[gen-model](https://github.com/Flysheep1223/gen-model)

从标准正态分布 N(0, I) 里随机采样、再解码出来的新人脸（不是训练集里的图）：

![从先验采样的人脸](assets/samples_from_prior.png)

## 快速开始

在本目录（`vae/`）下执行：

```bash
uv sync                                    # 创建虚拟环境并安装依赖（Python 3.12 + PyTorch）
uv run python scripts/download_celeba.py   # 下载数据（381MB，5.4 万张，支持断点续传）

uv run vae-train --epochs 1 --limit-batches 20   # 先花几十秒跑通
uv run vae-train --epochs 50 --scheduler cosine  # 正式训练到收敛，每轮约 35 秒
uv run vae-sample                               # 用训练好的模型生成图片
```

国内下载 PyPI 慢的话，可以先换镜像源：

```bash
export UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
```

## 目录结构

```
vae/
├── model.py    网络结构：卷积 / 全连接两套编码器、解码器 + 重参数化 + VAE
├── losses.py   损失函数：重构项（BCE）+ KL 散度项
├── data.py     数据加载（CelebA / MNIST）
├── train.py    训练循环（入口 vae-train）
├── sample.py   生成图片、隐空间插值（入口 vae-sample）
└── utils.py    设备选择、随机种子、画图
scripts/
├── download_celeba.py   下载 CelebA 人脸数据集
├── draw_one.py          从隐空间随机抽一个点，解码成一张图
├── latent_traversal.py  隐变量遍历实验（只改一个隐变量，看人脸怎么变）
└── arch_diagram.py      从 checkpoint 读出每一层，画网络结构图
```

建议阅读顺序：`model.py` → `losses.py` → `train.py` → `sample.py`。

## 网络结构图

```bash
uv run python scripts/arch_diagram.py     # 生成 outputs/architecture.png
```

图是脚本从 checkpoint 里逐层读出来的（卷积核、通道数、输出尺寸、参数量），不是手画的，所以和代码一致。

![网络结构图](assets/architecture.png)

## VAE 一句话原理

- 普通自编码器：每张图片对应隐空间里**一个确定的点**。
- VAE：每张图片对应**一个正态分布** N(μ, σ²)，并且用 KL 散度把这些分布都拉向标准正态 N(0, I)。

训练好之后，隐空间原点附近是“连续且没有洞”的，所以直接从 N(0, I) 采样一个 z 丢给解码器，就能得到一张新的图片。

### 编码器怎么输出一个分布？

最后一层输出 `2 × latent_dim` 个数，拆成两组：均值 μ 和对数方差 log σ²。
每个隐维度各自一个方差（对角协方差），维度之间假设独立。

### 采样怎么反向传播？（重参数化）

从 N(μ, σ²) 直接采样是不可导的，梯度传不到编码器。做法是把随机性挪到一个无关的噪声 ε 上：

```
z = μ + σ ⊙ ε,    ε ~ N(0, I)
```

对 μ 和 σ 来说，z 只是一个普通的加法和乘法。反向传播时，设 g 是解码器传回 z 的梯度，则编码器收到：

```
∂L/∂μ       = g + μ                （前一项来自解码器，后一项来自 KL）
∂L/∂log σ²  = ½σ·(ε·g) + ½(σ² - 1)
```

代码在 `vae/model.py` 的 `reparameterize` 函数，核心就是三行：

```python
std = torch.exp(0.5 * logvar)  # σ
eps = torch.randn_like(std)    # ε，不带梯度
return mu + eps * std          # z = μ + σ·ε
```

### 损失函数

```
loss = 重构项 + β · KL 项

重构项  = BCE(x̂, x) 对像素求和            “解码出来的东西要像原图”
KL 项   = -½ Σ (1 + log σ² - μ² - σ²)    “每个分布都要贴近 N(0, I)”
```

KL 项可以直接看出两股拉力：`μ²` 把均值拉向 0，`exp(log σ²) - 1 - log σ²` 把方差拉向 1。

### 两种网络结构

| 结构 | 用在哪 | 编码器 | 解码器 |
|---|---|---|---|
| `conv` | CelebA（64×64 彩色，默认） | 4 层卷积逐步把 64×64 压成 4×4 特征图 → 展平 → (μ, log σ²) | 转置卷积逐步放大回 64×64 |
| `mlp` | MNIST（28×28 灰度） | 784 → 512 → 256 → (μ, log σ²) | 镜像 |

“输出分布 → 重参数化采样”这部分两种结构完全一样。图像数据用卷积网络参数更少、效果更好。

## 实验结果

模型从随机初始化开始训练，一共 57 轮，没有用任何预训练权重。

| 训练阶段 | 测试损失（每张图，nats） |
|---|---|
| 第 1 轮 | 6508 |
| 第 10 轮 | 6331 |
| 第 22 轮 | 6311 |
| 最后 12 轮 | 6291 左右，波动不到 1，已收敛 |

最终测试损失 6291 = 重构项 6173 + KL 项 118。训练损失 6280 和测试损失很接近，说明提升空间主要受模型容量和 VAE 本身的限制。

![损失曲线](assets/history.png)

**重构**（上排原图，下排重构）：

![重构对比](assets/recon.png)

**隐空间插值**（每行从左边的人平滑变成右边的人，中间没有乱码）：

![隐空间插值](assets/interpolation.png)

**隐变量遍历**：其它 127 个隐变量固定为某张真实人脸的 μ，只让一个维度从 -3σ 均匀变到 +3σ（取 10 个值）。每一行是一个维度：

![隐变量遍历](assets/latent_traversal.png)

几个维度大概在控制什么（看图判断的）：

| 维度 | 取值从 -3 到 +3 时的变化 |
|---|---|
| 125 | 整体明暗：暗 → 亮，影响最大 |
| 104 | 肤色和发色：深肤色深发 → 浅肤色金发 |
| 120 | 背景明暗，同时发色也变浅 |
| 127 | 背景变亮，头发变多 |
| 108 | 长发 → 短发灰发，像是在变老 |
| 96 | 发色和发型：深色长发 → 浅色短发 |

两点观察：每个维度不是只管一件事（比如 104 同时改肤色和发色）；128 个维度全部在用，没有闲置的。

## 三个实验脚本

```bash
# 1) 从隐空间随机抽一个点，解码成一张图
uv run python scripts/draw_one.py
uv run python scripts/draw_one.py outputs/celeba/checkpoints/best.pt 7   # 指定随机种子，可复现

# 2) 从先验批量采样 + 在两张图之间做隐空间插值
uv run vae-sample

# 3) 隐变量遍历：固定其它隐变量，只改变一个，在 ±3σ 上均匀取 10 个值各生成一次
uv run python scripts/latent_traversal.py                    # 其它分量固定为 0
uv run python scripts/latent_traversal.py --anchor 0 --top 6  # 其它分量固定为某张真实人脸的 μ
uv run python scripts/latent_traversal.py --dims 125 104      # 指定要看哪些维度
```

遍历实验里 128 个维度看哪个？脚本会先把每个维度都试一遍（比较它在 -3 和 +3 时解码结果的差异），
按影响从大到小排序，打印排行表，再把影响最大的几个维度各画一行。
结果在 `outputs/celeba/traversal/traversal.png`，另有每个维度的单行图 `traversal_dimXXX.png`。

## 常用参数

没写的参数会自动取该数据集的推荐值（学习率、隐空间维度、网络结构等）。

| 参数 | 说明 |
|---|---|
| `--epochs 50 --scheduler cosine` | 训练到收敛：学习率按余弦曲线降到接近 0，损失走平 |
| `--patience 10` | 早停：测试损失连续 10 轮下降不到 `--min-delta` 就停（默认 0 = 不早停） |
| `--init-from X.pt` | 从已有权重继续训练 |
| `--beta 4` | β-VAE：更强地贴近先验，隐空间更规整，但重构更模糊 |
| `--latent-dim 256` | 改隐空间维度（CelebA 默认 128，MNIST 默认 20） |
| `--base-channels 64` | 仅 conv：第一层卷积的通道数，之后逐层翻倍（默认 32） |
| `--max-images 5000` | 只用前 5000 张训练（快速实验） |
| `--device cpu` | 强制用 CPU（默认自动选 cuda / mps / cpu） |

关于“训练到收敛”：固定学习率时 VAE 的损失会拖着一条长尾一直慢慢降，不会真正停下来。
推荐用 `--scheduler cosine`，学习率降到接近 0 后损失就平了。

## 训练输出（`outputs/celeba/`）

- `figures/recon_epochXX.png`：上排原图，下排重构
- `figures/sample_epochXX.png`：从先验 N(0, I) 采样生成的“新”图
- `figures/history.png`：损失曲线，含重构项 / KL 项拆解
- `checkpoints/best.pt`、`last.pt`：模型权重（已转成 CPU 张量，任何机器都能加载）

## 可以动手试的实验

1. 把 `--beta` 设成 0：KL 消失，退化成带噪声的自编码器，再从先验采样，看看是不是一团噪点。
2. 把 `--beta` 设成 4 以上：隐空间更规整，可能更接近“一个维度只管一个属性”，但重构更模糊。
3. 把 `--latent-dim` 改成 2 或 4：隐空间太小，“装不下”一张人脸的信息，生成的人脸会很模糊。
4. 把 `--base-channels` 从 32 提到 64，看重构质量的变化。

## 可选：MNIST 手写数字

```bash
uv run vae-train --dataset mnist                      # 全连接网络，28×28，隐空间 20 维，每轮约 2 秒
uv run vae-train --dataset mnist --latent-dim 2       # 隐空间 2 维，可以画出散点图
uv run vae-sample --checkpoint outputs/mnist/checkpoints/best.pt --out-dir outputs/mnist/samples
```

- 数据由 torchvision 自动下载到 `data/MNIST/`。
- 只有 MNIST 会额外输出 `figures/latent_epochXX.png`（测试集在隐空间中的位置，按数字类别上色），因为需要类别标签。
- 可以试：`--latent-dim 2` 训练后看 10 个数字在平面上是不是各自聚成一团。

## 关于数据来源

- CelebA：官方托管在 Google Drive，国内一般连不上。这里从 HuggingFace 的国内镜像 `hf-mirror.com`
  下载 `tpremoli/CelebA-attrs`（就是 CelebA 的对齐人脸原图 178×218，另带 40 个属性标签）。
  `scripts/download_celeba.py` 默认只下第 1 个分片（5.4 万张），加 `--all` 下全部 16 万张。
- MNIST：torchvision 自动下载。
