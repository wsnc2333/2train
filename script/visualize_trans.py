from pathlib import Path
import random

import matplotlib.pyplot as plt
import torch
from torchvision.transforms import v2

# 同时支持直接运行脚本和 python -m script.visualize_trans。
if __package__:
    from .construct import FoodImageDataset
    from .train_transform import train_transform
else:
    from construct import FoodImageDataset
    from train_transform import train_transform


def visualizeTrans() -> None:
    # 11个种类各随机选取1张图片
    # 根据脚本位置定位项目，避免切换工作目录后找不到图片。
    project_root = Path(__file__).resolve().parent.parent
    dataset = FoodImageDataset(project_root / "data" / "food11" / "training")
    indices_by_class = {label: [] for label in range(11)}
    for index, label in enumerate(dataset.labels):
        indices_by_class[label].append(index)

    missing = [label for label, indices in indices_by_class.items() if not indices]
    if missing:
        raise ValueError(f"训练集中缺少这些类别，无法逐类展示：{missing}")

    selected_indices = [random.choice(indices_by_class[label]) for label in range(11)]

    # 直接读取训练流程中的标准化参数，避免可视化使用另一套均值、标准差。
    normalize = train_transform.transforms[-1]
    if not isinstance(normalize, v2.Normalize):
        raise ValueError("此可视化脚本要求 train_transform 的最后一步为 v2.Normalize")
    mean = torch.tensor(normalize.mean).view(3, 1, 1)
    std = torch.tensor(normalize.std).view(3, 1, 1)

    # 每行放三组“原图 / 增强图”，四行容纳全部 11 个类别。
    fig, axes = plt.subplots(4, 6, figsize=(15, 10), layout="constrained")
    fig.suptitle("Food-11: Original vs. Random Training Augmentation", fontsize=16)
    for ax in axes.flat:
        ax.axis("off")

    #调用train_transform
    for position, index in enumerate(selected_indices):
        original, label = dataset[index]
        # Dataset 不传 transform，保留原图；对副本单独执行训练增强。
        augmented = train_transform(original.clone())

        #重新把图片变为人眼可识别的形式
        # 反标准化：x = normalized_x * std + mean。
        # clamp 仅用于显示；训练数据不需要在这里还原或截断。
        restored = (augmented * std + mean).clamp(0, 1)
        # matplotlib 彩色图片需要 [H, W, C]，而 PyTorch 使用 [C, H, W]。
        original_display = original.permute(1, 2, 0).cpu().numpy()
        augmented_display = restored.detach().permute(1, 2, 0).cpu().numpy()

        #display
        row = position // 3
        column = (position % 3) * 2
        filename = Path(dataset.image_paths[index]).name
        axes[row, column].imshow(original_display)
        axes[row, column].set_title(f"Original | Class {label}\n{filename}", fontsize=9)
        axes[row, column + 1].imshow(augmented_display)
        axes[row, column + 1].set_title(f"Augmented | Class {label}", fontsize=9)

    # 每次运行都会重新抽样、随机增强；用图窗工具栏可以保存结果。
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    visualizeTrans()
