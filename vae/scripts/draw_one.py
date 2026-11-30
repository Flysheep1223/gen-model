"""从隐空间随机抽一个 z，解码成一张图片。

用法：
    uv run python scripts/draw_one.py                                     # 默认用 CelebA 模型，每次结果不同
    uv run python scripts/draw_one.py outputs/celeba/checkpoints/best.pt 7  # 指定模型和随机种子（可复现）
"""

import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.utils import save_image

# 让 Python 能找到项目里的 vae 包
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vae.model import VAE  # noqa: E402


def main() -> None:
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "outputs/celeba/checkpoints/best.pt"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else None
    if seed is not None:
        torch.manual_seed(seed)  # 固定种子，抽到的 z 就可复现

    device = torch.device("cpu")  # 只解码一张图，CPU 就够了
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = VAE(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        # 第 1 步：从标准正态 N(0, I) 里抽一个 z —— 这就是“隐空间里的一个点”
        z = torch.randn(1, model.latent_dim)
        # 第 2 步：只经过解码器，变成像素概率，再 reshape 成 [1, C, H, W] 的图片
        img = model.decode(z).view(1, *model.img_shape)

    print(f"模型: {ckpt_path}（{ckpt.get('dataset', 'celeba')}，隐空间 {model.latent_dim} 维）")
    if model.latent_dim <= 24:
        print("抽到的 z =", [round(v, 3) for v in z[0].tolist()])
    print("‖z‖ =", round(z.norm().item(), 3), f"（√{model.latent_dim} = {model.latent_dim ** 0.5:.2f} 是标准正态下的典型长度）")

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    small = out_dir / "draw_one.png"
    big = out_dir / "draw_one_big.png"
    save_image(img, str(small))
    c, h, w = model.img_shape
    scale = max(1, 448 // h)  # 放大到约 448 像素宽
    Image.open(small).resize((w * scale, h * scale), Image.NEAREST).save(big)
    print(f"已保存 {small}（{c}×{h}×{w}）和 {big}（放大 {scale} 倍）")


if __name__ == "__main__":
    main()
