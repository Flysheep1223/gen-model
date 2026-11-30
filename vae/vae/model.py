"""VAE 网络结构：编码器输出正态分布，解码器把采样到的 z 变回图片。

核心思路（对应 README 里的图）：
- 普通自编码器：  x → 编码器 → 一个确定的点 z → 解码器 → x̂
- VAE：           x → 编码器 → 一个正态分布 N(μ, σ²) → 采样 z → 解码器 → x̂

提供两套网络结构，由 VAE(arch=...) 选择：
- "mlp"  ：全连接网络，适合 MNIST 这种 28×28 的小图（简单、好读懂）
- "conv" ：卷积网络，适合 CelebA 这种 64×64 的人脸（参数少、能利用图像的空间结构）

“编码器输出 2×latent_dim 个数 → 拆成 μ 和 log σ² → 重参数化采样”
这部分对两种结构完全一样，所以放在 VAE 类里，不重复写。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


# ===========================================================================
# 结构一：全连接（MLP）—— 用于 MNIST
# ===========================================================================
class Encoder(nn.Module):
    """编码器：输入图片，输出“对角协方差”的正态分布的参数。

    关键点：最后一层不再输出 latent_dim 个数，而是 2 * latent_dim 个数，
    拆成两组 —— 均值 μ 和 对数方差 log σ²。
    （每个隐维度各自一个方差，维度之间假设独立，所以不需要完整的协方差矩阵。）
    """

    def __init__(self, input_dim: int = 784, hidden_dims: tuple[int, ...] = (512, 256), latent_dim: int = 20):
        super().__init__()
        self.latent_dim = latent_dim

        # 共享的骨干网络：把 784 维像素压成 256 维特征
        layers: list[nn.Module] = [nn.Flatten()]  # [B, 1, 28, 28] → [B, 784]
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.backbone = nn.Sequential(*layers)

        # 两个“头”：一个出均值，一个出对数方差。
        # 注意两个头后面都没有激活函数 —— μ 和 log σ² 的取值范围都是整个实数轴。
        self.fc_mu = nn.Linear(prev, latent_dim)
        self.fc_logvar = nn.Linear(prev, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (mu, logvar)，形状都是 [B, latent_dim]。"""
        h = self.backbone(x)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    """解码器：输入隐向量 z，输出 784 个像素“等于 1 的概率”。

    最后一层用 Sigmoid，所以输出范围是 (0, 1)，可以直接和 [0, 1] 的图片算二分类交叉熵。
    """

    def __init__(self, latent_dim: int = 20, hidden_dims: tuple[int, ...] = (256, 512), output_dim: int = 784):
        super().__init__()
        self.output_dim = output_dim

        layers: list[nn.Module] = []
        prev = latent_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers += [nn.Linear(prev, output_dim), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: [B, latent_dim] → 返回 [B, 784] 的像素概率。"""
        return self.net(z)


# ===========================================================================
# 结构二：卷积网络 —— 用于 CelebA 人脸
# ===========================================================================
def _conv_down_block(c_in: int, c_out: int) -> nn.Sequential:
    """下采样块：Conv(步长 2) 让边长减半，再接 BatchNorm 稳定训练、ReLU 增加非线性。"""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=4, stride=2, padding=1),  # H → H/2
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


def _conv_up_block(c_in: int, c_out: int) -> nn.Sequential:
    """上采样块：转置卷积(步长 2) 让边长翻倍 —— 就是“反卷积”，把特征图放大。"""
    return nn.Sequential(
        nn.ConvTranspose2d(c_in, c_out, kernel_size=4, stride=2, padding=1),  # H → 2H
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


def _channel_plan(in_channels: int, img_size: int, base_channels: int, max_channels: int):
    """规划编码器每一层的通道数。

    从 base_channels 开始，每下采样一次通道数翻倍（空间变小、通道变多，是 CNN 的常见规律），
    直到 max_channels 为止。一直降到 4×4 的特征图为止，所以下采样次数 = log2(img_size / 4)。
    例：img_size=64 → 下采样 4 次：64 → 32 → 16 → 8 → 4。
    """
    n_down = int(math.log2(img_size / 4))
    assert img_size == 4 * 2**n_down, "img_size 必须是 4 的倍数且是 2 的幂，例如 32 / 64 / 128"
    channels = []
    c_in = in_channels
    for i in range(n_down):
        c_out = min(base_channels * 2**i, max_channels)
        channels.append((c_in, c_out))
        c_in = c_out
    return channels


class ConvEncoder(nn.Module):
    """卷积编码器：图片 → 一路卷积压成 4×4 的特征图 → 展平 → 两个全连接头出 μ 和 log σ²。"""

    def __init__(self, in_channels: int, img_size: int, latent_dim: int, base_channels: int = 32, max_channels: int = 256):
        super().__init__()
        self.latent_dim = latent_dim
        plan = _channel_plan(in_channels, img_size, base_channels, max_channels)
        self.features = nn.Sequential(*[_conv_down_block(ci, co) for ci, co in plan])
        c_last = plan[-1][1]
        self.flat_dim = c_last * 4 * 4
        self.flatten = nn.Flatten()
        # 和 MLP 版一样：两个头，后面不加激活函数
        self.fc_mu = nn.Linear(self.flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flat_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.flatten(self.features(x))  # [B, C, 4, 4] → [B, C*16]
        return self.fc_mu(h), self.fc_logvar(h)


class ConvDecoder(nn.Module):
    """卷积解码器：z → 全连接升维 → reshape 成 4×4 特征图 → 一路转置卷积放大到原图大小。"""

    def __init__(self, out_channels: int, img_size: int, latent_dim: int, base_channels: int = 32, max_channels: int = 256):
        super().__init__()
        plan = _channel_plan(out_channels, img_size, base_channels, max_channels)
        self.c_last = plan[-1][1]  # 4×4 特征图的通道数（最多）
        self.fc = nn.Linear(latent_dim, self.c_last * 4 * 4)

        # 解码器的层顺序是编码器的“镜像”：通道数从多变少，分辨率从低变高。
        # 编码器的第 i 层把 ci → co，解码器对应的一层就把 co → ci。
        # 例（64×64）：编码 3→32→64→128→256，解码 256→128→64→32，最后一层 32→3。
        up_plan = [(co, ci) for ci, co in reversed(plan[1:])]  # 不含最后落到图片通道的那一层
        self.ups = nn.Sequential(*[_conv_up_block(ci, co) for ci, co in up_plan])
        self.final = nn.Sequential(
            # 最后一个上采样层：把通道数降回图片的通道数（灰度 1 / 彩色 3），不加 BN 和 ReLU
            nn.ConvTranspose2d(plan[0][1], out_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),  # 输出每个像素“为 1”的概率，范围 (0, 1)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(z.size(0), self.c_last, 4, 4)  # [B, latent] → [B, C, 4, 4]
        img = self.final(self.ups(h))  # [B, C, H, W]
        # 和 MLP 版的解码器保持一致：返回展平的 [B, C*H*W]，这样算损失时代码完全通用
        return img.view(z.size(0), -1)


# ===========================================================================
# 两种结构共用的部分
# ===========================================================================
def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """重参数化技巧：从 N(μ, σ²) 采样，但保持梯度可以回传。

    难处：z ~ N(μ, σ²) 是一个“采样”操作，采样本身不可导，梯度传不到 μ 和 σ 上。
    解法：把随机性挪到一个与参数无关的噪声 ε 上：
        z = μ + σ ⊙ ε,   ε ~ N(0, I)
    这样对 μ、σ 来说 z 只是一个普通的可导函数，反向传播畅通；
    而随机性全部来自 ε，采样效果完全等价。

    传入的是 log σ² 而不是 σ²：
    - 网络输出可以是任意实数，而方差必须 > 0，exp() 正好把实数轴映射到 (0, +∞)
    - 训练更稳定，数值范围更好控制
    """
    std = torch.exp(0.5 * logvar)  # σ = exp(log σ² / 2)
    eps = torch.randn_like(std)  # ε ~ N(0, I)，形状和 std 一样
    return mu + eps * std


class VAE(nn.Module):
    """把编码器和解码器拼起来。

    参数：
    - arch       : "mlp" 或 "conv"
    - img_size   : 图片边长（正方形）
    - in_channels : 图片通道数（灰度 1，彩色 3）
    - latent_dim : 隐空间维度
    - hidden_dims: 仅 mlp 使用，隐藏层宽度

    兼容说明：早期 checkpoint 的配置是 input_dim / hidden_dims / latent_dim（MNIST），
    所以保留了 input_dim 参数，由它反推出 img_size 和 in_channels。
    """

    def __init__(
        self,
        input_dim: int | None = None,
        hidden_dims: tuple[int, ...] = (512, 256),
        latent_dim: int = 20,
        *,
        arch: str = "mlp",
        img_size: int | None = None,
        in_channels: int | None = None,
        base_channels: int = 32,
    ):
        super().__init__()
        if img_size is None:
            # 老的 MNIST 配置：只有 input_dim=784，反推出 28×28、单通道
            img_size = int(math.isqrt(input_dim or 784))
        if in_channels is None:
            in_channels = (input_dim or img_size * img_size) // (img_size * img_size)
        self.arch = arch
        self.img_size = img_size
        self.in_channels = in_channels
        self.img_shape = (in_channels, img_size, img_size)
        self.latent_dim = latent_dim

        if arch == "mlp":
            input_dim = in_channels * img_size * img_size
            self.encoder = Encoder(input_dim, hidden_dims, latent_dim)  # type: ignore[assignment]
            self.decoder = Decoder(latent_dim, hidden_dims[::-1], input_dim)  # type: ignore[assignment]
        elif arch == "conv":
            self.encoder = ConvEncoder(in_channels, img_size, latent_dim, base_channels)  # type: ignore[assignment]
            self.decoder = ConvDecoder(in_channels, img_size, latent_dim, base_channels)  # type: ignore[assignment]
        else:
            raise ValueError(f"未知网络结构 {arch!r}，可选: mlp / conv")

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x → (μ, log σ²)。"""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z → 重构出来的像素概率，形状 [B, C*H*W]（展平的，方便直接算损失）。"""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """完整前向：x → (μ, log σ²) → 采样 z → 重构 x̂。

        返回 (recon, mu, logvar)：recon 是展平的 [B, C*H*W]，后两者用来算 KL 损失。
        """
        mu, logvar = self.encoder(x)
        z = reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar

    @torch.no_grad()
    def generate(self, n: int, device: torch.device | str = "cpu") -> torch.Tensor:
        """“生成”新图片：不经过编码器，直接从先验 N(0, I) 采样 z 再解码。

        之所以能这样做：KL 项已经把每个样本的分布拉向了 N(0, I)，
        所以隐空间原点附近是“没有洞”的，从那里随便取一个 z 解码出来都像一张图。

        返回 [N, C, H, W]，可以直接用 torchvision.utils.save_image 保存。
        """
        z = torch.randn(n, self.latent_dim, device=device)
        return self.decoder(z).view(-1, *self.img_shape)
