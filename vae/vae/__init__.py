"""VAE 学习项目。

子模块划分：
- model   : 网络结构（MLP / 卷积 两套编码器、解码器 + 重参数化 + VAE 整体）
- losses  : 损失函数（重构项 + KL 散度项）
- data    : 数据加载（CelebA 人脸 / MNIST 手写数字）
- train   : 训练入口
- sample  : 用训练好的模型生成图片
- utils   : 设备选择、随机种子、画图等小工具
"""

from .model import ConvDecoder, ConvEncoder, Decoder, Encoder, VAE

__all__ = ["Encoder", "Decoder", "ConvEncoder", "ConvDecoder", "VAE"]
