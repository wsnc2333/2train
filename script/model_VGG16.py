"""课件 D 配置的 VGG16：13 个卷积层 + 3 个全连接层，输出 11 类。"""
import torch
import torch.nn as nn
from torchvision.models import vgg16


def build_vgg16(
    num_classes: int = 11,
    pretrained: bool = False,
    freeze_features: bool = False,
    dropout: float = 0.5,
):

    if pretrained:
        raise ValueError("课件要求不使用预训练权重，pretrained 必须为 False")
    if freeze_features:
        raise ValueError("从零训练不能冻结随机初始化的特征层，freeze_features 必须为 False")

    # 直接使用 torchvision 已封装好的 VGG16，不重复手写网络
    # 直接指定类别数，最后一层也使用 torchvision 的 VGG 初始化规则。
    # 保留标准 VGG16（不额外加入 BN），全部参数参与训练。
    # 输出 logits，不加 Softmax，由 CrossEntropyLoss 处理。
    model = vgg16(weights=None, num_classes=num_classes, dropout=dropout)

    return model


if __name__ == "__main__":

    model = build_vgg16(
        num_classes=11,
        pretrained=False,
        freeze_features=False,
    )
    print(model)
    print("卷积层：", sum(isinstance(layer, nn.Conv2d) for layer in model.modules()))
    print("全连接层：", sum(isinstance(layer, nn.Linear) for layer in model.modules()))
    model.eval()
    with torch.inference_mode():
        example = torch.randn(1, 3, 224, 224)
        outputs = model(example)
    print("输入：", example.shape)
    print("输出：", outputs.shape)
