"""VAE 的损失函数 = 重构项 + KL 散度项。

VAE 最大化的是“证据下界”（ELBO）：
    ELBO = E_q(z|x)[ log p(x|z) ]  -  KL( q(z|x) ‖ p(z) )
           └──── 重构项 ────┘      └──── 正则项 ────┘
    q(z|x) = N(μ, σ²) 是编码器为图片 x 猜的分布；p(z) = N(0, I) 是先验。
训练时最小化它的相反数：loss = 重构损失 + β · KL。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def reconstruction_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """重构项：-E[log p(x|z)]，对 batch 取平均，对像素求和。

    解码器输出的是每个像素“为 1”的概率，目标图片取值 [0, 1]，
    所以用二分类交叉熵（BCE）—— 它正好等于伯努利分布的负对数似然。

    注意是 reduction="none" 后手动 sum 像素：
    - 对像素“求和”而不是“求平均”，这样它和下面的 KL 项量级才匹配（KL 也是对隐维度求和的）。
      如果这里取平均，重构项会被缩小约 784 倍，KL 会占主导，模型倾向于忽略输入。
    - 两项都用“每张图多少 nats”为单位，加起来才有意义。
    """
    return F.binary_cross_entropy(recon, target, reduction="none").sum(dim=1).mean()


def kl_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL 散度项：KL( N(μ, σ²) ‖ N(0, I) )，对每个隐维度求和，对 batch 取平均。

    两个对角高斯之间的 KL 有闭式解（d 是隐空间维度）：
        KL = ½ Σ_{i=1..d} [ log(1/σ_i²) + (σ_i² + μ_i²) / 1 - 1 ]
            = -½ Σ_i [ 1 + log σ_i² - μ_i² - σ_i² ]
    这就是代码里那一行。它是“每个维度各自算再相加”，因为各维度独立。

    直观理解这个式子对 μ 和 σ 的“拉力”：
    - μ_i² ：均值离 0 越远惩罚越大 → 把分布的中心拉向原点
    - exp(log σ_i²) - 1 - log σ_i²：当且仅当 σ_i² = 1 时取最小值 0 → 把方差拉向 1
    这正是“加 KL 散度之后：均值被拉向 0，方差被拉向 1”那张图。
    """
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()


def vae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """把两项加起来。返回 (总损失, 重构项, KL 项)，后两个只用来记录和画图。

    β = 1     : 标准 VAE
    β > 1     : β-VAE，更强调“贴近先验”，隐空间更规整，但重构更模糊
    β = 0     : 退化成带噪声的自编码器，隐空间会出现“洞”，不能直接从先验采样
    """
    recon_term = reconstruction_loss(recon, target)
    kl_term = kl_loss(mu, logvar)
    return recon_term + beta * kl_term, recon_term, kl_term
