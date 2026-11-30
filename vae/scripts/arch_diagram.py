"""画出当前 VAE 的网络结构图。

图不是手画的：脚本直接加载 checkpoint，逐层读出编码器 / 解码器的真实结构
（卷积核、步长、通道数、输出尺寸、参数量），所以图和代码一定一致。

用法：
    uv run python scripts/arch_diagram.py                              # 默认读 outputs/celeba/checkpoints/best.pt
    uv run python scripts/arch_diagram.py outputs/celeba/checkpoints/last.pt --out outputs/arch_last.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vae.model import VAE  # noqa: E402

# 配色
C_ENC = ("#DCE9F7", "#3B6FB6")  # 编码器：蓝
C_REP = ("#FDE6CF", "#D9822B")  # 重参数化：橙
C_DEC = ("#DDEFD9", "#4C9A4C")  # 解码器：绿
C_IO = ("#F2F2F2", "#7F7F7F")  # 输入 / 输出：灰
C_LOSS = ("#F7DADA", "#C0392B")  # 损失：红
C_KL = "#8E44AD"  # KL 虚线：紫


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="画 VAE 网络结构图")
    p.add_argument("--checkpoint", type=str, default="outputs/celeba/checkpoints/best.pt")
    p.add_argument("--out", type=str, default="outputs/architecture.png")
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


def setup_font() -> None:
    """中文用 Hiragino Sans GB；μ、σ、⊙、½ 这类符号它没有，交给后面的字体补（matplotlib 会按字形逐个回退）。"""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    cjk = [n for n in ("Hiragino Sans GB", "PingFang SC", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC") if n in installed]
    plt.rcParams["font.sans-serif"] = cjk + ["STIXGeneral", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def n_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def describe_encoder(model: VAE) -> list[dict]:
    """把编码器拆成一个个方块：4 个下采样块 + 展平。"""
    blocks = []
    side = model.img_size
    for seq in model.encoder.features:
        conv = seq[0]
        out_c = conv.out_channels
        side //= 2
        blocks.append(dict(
            title=f"Conv {conv.kernel_size[0]}×{conv.kernel_size[1]}, stride {conv.stride[0]}",
            line2=f"{conv.in_channels} → {out_c}",
            line3="BN · ReLU",
            out=f"{out_c}×{side}×{side}",
            params=n_params(seq),
        ))
    flat = model.encoder.flat_dim
    c_last = model.encoder.c_last if hasattr(model.encoder, "c_last") else flat // 16
    blocks.append(dict(title="Flatten 展平", line2=f"{c_last}×4×4 → {flat}", line3="", out=f"{flat}", params=0))
    return blocks


def describe_decoder(model: VAE) -> list[dict]:
    """把解码器拆成一个个方块：全连接 + 各个上采样块（按数据流顺序）。"""
    fc = model.decoder.fc
    c_last = model.decoder.c_last
    side = 4
    blocks = [dict(title=f"Linear {fc.in_features} → {fc.out_features}", line2=f"reshape 成 {c_last}×4×4",
                   line3="ReLU", out=f"{c_last}×4×4", params=n_params(fc))]
    for seq in model.decoder.ups:
        conv = seq[0]
        out_c = conv.out_channels
        side *= 2
        blocks.append(dict(title=f"ConvT {conv.kernel_size[0]}×{conv.kernel_size[1]}, stride {conv.stride[0]}",
                           line2=f"{conv.in_channels} → {out_c}", line3="BN · ReLU", out=f"{out_c}×{side}×{side}",
                           params=n_params(seq)))
    conv = model.decoder.final[0]
    side *= 2
    blocks.append(dict(title=f"ConvT {conv.kernel_size[0]}×{conv.kernel_size[1]}, stride {conv.stride[0]}",
                       line2=f"{conv.in_channels} → {conv.out_channels}", line3="Sigmoid", out=f"{conv.out_channels}×{side}×{side}",
                       params=n_params(model.decoder.final)))
    return blocks


# ---------------------------------------------------------------------------
# 画图小工具
# ---------------------------------------------------------------------------
def box(ax, x0, x1, y0, y1, lines, color, fontsize=8.6, title_bold=True):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=color[0], edgecolor=color[1], linewidth=1.4))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    lines = [l for l in lines if l]
    n = len(lines)
    gap = (y1 - y0) / (n + 0.6)
    for i, line in enumerate(lines):
        y = cy + gap * ((n - 1) / 2 - i)
        first = i == 0
        ax.text(cx, y, line, ha="center", va="center", fontsize=fontsize if first else fontsize - 0.8,
                fontweight="bold" if (first and title_bold) else "normal", color="#222222")


def arrow(ax, pts, color="#444444", lw=1.3, ls="-", head=9):
    """沿折线 pts 画箭头（最后一段带箭头）。"""
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=2)
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle=f"-|>,head_length={head/28},head_width={head/70}", color=color, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0), zorder=3)


def main() -> None:
    args = parse_args()
    setup_font()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = VAE(**ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"])
    if model.arch != "conv":
        sys.exit("这个脚本目前只画卷积版（conv）结构")
    L, (C, S, _) = model.latent_dim, model.img_shape
    enc, dec = describe_encoder(model), describe_decoder(model)
    n_enc, n_dec = n_params(model.encoder), n_params(model.decoder)
    print(f"编码器 {n_enc:,} 个参数，解码器 {n_dec:,} 个参数，共 {n_enc + n_dec:,}")

    fig = plt.figure(figsize=(16.6, 9.8))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16.6)
    ax.set_ylim(0, 9.8)
    ax.axis("off")

    ax.text(8.3, 9.4, f"VAE 网络结构（CelebA {C}×{S}×{S} 彩色人脸，隐空间 {L} 维）", ha="center", va="center", fontsize=15, fontweight="bold")

    # ---------------- 编码器（第一行，从左到右） ----------------
    YA0, YA1, W = 6.9, 8.2, 1.45
    ax.text(0.25, 8.55, f"编码器 Encoder　{n_enc:,} 个参数", ha="left", va="center", fontsize=10.5, fontweight="bold", color=C_ENC[1])
    box(ax, 0.25, 1.7, YA0, YA1, ["输入图片 $x$", f"{C}×{S}×{S}", "", "像素值 0~1"], C_IO)
    xs = [1.95, 3.8, 5.65, 7.5, 9.35]
    enc_pos = []
    for x, b in zip(xs, enc):
        box(ax, x, x + W, YA0, YA1, [b["title"], b["line2"], b["line3"], f"输出 {b['out']}"], C_ENC)
        enc_pos.append((x, x + W))
    prev = (1.7, 0.85)
    for (x0, x1) in enc_pos:
        arrow(ax, [(prev[0], 7.55), (x0, 7.55)])
        prev = (x1, (x0 + x1) / 2)

    # ---------------- 重参数化（中部） ----------------
    ax.text(12.7, 6.62, "重参数化（采样）", ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_REP[1])
    fc_mu, fc_lv = model.encoder.fc_mu, model.encoder.fc_logvar
    box(ax, 9.35, 10.9, 4.95, 5.85, ["fc_mu", f"Linear {fc_mu.in_features} → {L}", "均值 $\\mu$"], C_ENC)
    box(ax, 9.35, 10.9, 3.3, 4.2, ["fc_logvar", f"Linear {fc_lv.in_features} → {L}", "对数方差 $\\log\\sigma^2$"], C_ENC)
    box(ax, 11.5, 13.05, 4.95, 5.85, ["$\\epsilon \\sim N(0, I)$", f"{L} 维随机噪声", "（不带梯度）"], C_REP)
    box(ax, 11.5, 13.05, 3.3, 4.2, ["$\\sigma = \\exp(\\frac{1}{2}\\,\\log\\sigma^2)$", "标准差"], C_REP)
    box(ax, 13.7, 15.3, 3.85, 5.3, ["$z = \\mu + \\sigma \\odot \\epsilon$", f"{L} 维隐向量"], C_REP, fontsize=9.4)

    arrow(ax, [(9.8, YA0), (9.8, 5.85)])                                  # Flatten → μ
    arrow(ax, [(9.35, 7.3), (9.1, 7.3), (9.1, 3.75), (9.35, 3.75)])       # Flatten → log σ²
    arrow(ax, [(10.9, 3.75), (11.5, 3.75)])                                # log σ² → σ
    arrow(ax, [(13.05, 3.75), (13.7, 4.1)])                                # σ → z
    arrow(ax, [(13.05, 5.4), (13.7, 5.0)])                                 # ε → z
    arrow(ax, [(10.5, 5.85), (10.5, 6.25), (14.5, 6.25), (14.5, 5.3)])     # μ → z（从上方绕过去）

    # ---------------- 解码器（第三行，从右到左） ----------------
    YC0, YC1 = 0.9, 2.1
    ax.text(0.3, 0.62, f"解码器 Decoder　{n_dec:,} 个参数", ha="left", va="center", fontsize=10.5, fontweight="bold", color=C_DEC[1])
    dec_x = [13.7, 11.5, 9.35, 7.2, 5.05]
    dec_pos = []
    for x, b in zip(dec_x, dec):
        lines = [b["title"], b["line2"], b["line3"], f"输出 {b['out']}"]
        box(ax, x, x + W, YC0, YC1, lines, C_DEC)
        dec_pos.append((x, x + W))
    box(ax, 3.1, 4.5, YC0, YC1, ["重构 $\\hat{x}$", f"{C}×{S}×{S}", "每个像素为 1 的概率"], C_IO)
    # 每张图的损失大小从训练记录里读（测试集最后一轮），不是写死的
    last_loss = ckpt.get("history", {}).get("test_loss", [None])[-1]
    loss_line = f"约 {last_loss:,.0f} nats / 张" if last_loss else ""
    box(ax, 0.3, 2.3, YC0, YC1, ["损失 $L$", "$\\mathrm{BCE}(\\hat{x}, x) + \\beta\\cdot\\mathrm{KL}$", loss_line], C_LOSS, fontsize=9)

    arrow(ax, [(14.5, 3.85), (14.5, YC1)])                                 # z → 解码器第一层
    for i in range(len(dec_pos) - 1):
        arrow(ax, [(dec_pos[i][0], 1.5), (dec_pos[i + 1][1], 1.5)])
    arrow(ax, [(dec_pos[-1][0], 1.5), (4.5, 1.5)])
    arrow(ax, [(3.1, 1.5), (2.3, 1.5)])
    ax.text(2.7, 1.72, "BCE", ha="center", va="bottom", fontsize=8.5, color="#C0392B")

    # x 作为重构目标，直接送到损失
    arrow(ax, [(0.85, YA0), (0.85, 2.1)], color=C_IO[1])
    ax.text(0.98, 4.5, "原图 $x$\n（重构的目标）", ha="left", va="center", fontsize=8.5, color=C_IO[1])

    # KL：只用 μ 和 log σ²，不经过解码器
    arrow(ax, [(9.8, 3.3), (9.8, 2.7), (1.4, 2.7), (1.4, 2.1)], color=C_KL, ls=(0, (5, 3)))
    arrow(ax, [(9.35, 5.4), (8.85, 5.4), (8.85, 2.95), (1.7, 2.95), (1.7, 2.1)], color=C_KL, ls=(0, (5, 3)))
    ax.text(5.3, 3.1, "$\\mathrm{KL}(\\,N(\\mu, \\sigma^2)\\,\\|\\,N(0, I)\\,)$：只用 $\\mu$ 和 $\\log\\sigma^2$，不经过解码器", ha="center", va="bottom", fontsize=8.8, color=C_KL)

    # 反向传播
    arrow(ax, [(1.3, YC0), (1.3, 0.35), (15.95, 0.35), (15.95, 4.6), (15.3, 4.6)], color="#C0392B", ls=(0, (6, 3)), lw=1.4)
    ax.text(8.6, 0.14, "反向传播：梯度从损失出发，经解码器回到 $z$，再经 $z = \\mu + \\sigma \\odot \\epsilon$ 传回 $\\mu$ 和 $\\sigma$，最后到达编码器",
            ha="center", va="center", fontsize=9, color="#C0392B")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"已保存 {out}")


if __name__ == "__main__":
    main()
