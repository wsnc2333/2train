import os
from pathlib import Path
import torch
from torchvision.io import decode_image
from torchvision.transforms import v2
from torch.utils.data import Dataset, DataLoader
import glob

# 兼容直接运行 script 中的脚本，以及从项目根目录导入 script.construct。
if __package__:
    from .train_transform import IMAGE_SIZE, train_transform
else:
    from train_transform import IMAGE_SIZE, train_transform


# 构造数据集
class FoodImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        # 查找当前划分中的图片；root_dir 可以是训练、验证或测试目录。
        self.image_paths = sorted(glob.glob(os.path.join(root_dir, "*.jpg")))
        if not self.image_paths:
            raise ValueError(f"目录中没有找到 .jpg 图片，请检查 root_dir：{root_dir}")

        # 收集文件名中的类别编号，例如 3_100.jpg 的类别为整数 3。
        class_names = set()
        for img_path in self.image_paths:
            filename = os.path.basename(img_path)
            class_name = int(filename.split("_")[0])
            if not 0 <= class_name <= 10:
                raise ValueError(f"类别编号应在 0 到 10 之间：{filename}")
            class_names.add(class_name)
        
        # 按整数排序，避免字符串排序把 10 放到 2 前面。
        self.class_names = sorted(class_names)
        # 与 image_paths 保持相同顺序，让第 i 个标签对应第 i 张图片。
        # 文件名已经提供类别编号，不重新编号，确保不同划分的标签含义一致。
        self.labels = []
        for img_path in self.image_paths:
            class_name = int(os.path.basename(img_path).split("_")[0])
            self.labels.append(class_name)




    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        # 返回 [3, H, W] 的 uint8 张量；浮点转换和标准化交给 transform。
        image = decode_image(img_path, mode="RGB")
        label = self.labels[idx]

        if self.transform is not None:
            image = self.transform(image)
        return image, label

# 创建实例化数据集，并使用transform
# 根据当前文件的位置定位数据，避免运行目录不同导致相对路径失效。
data_root = Path(__file__).resolve().parent.parent / "data" / "food11"

# 验证时不用随机增强，但仍需统一尺寸、转浮点并进行同样的标准化。
# 从训练流程末尾读取 Normalize 的参数，确保两个划分的数值处理一致。
normalization = train_transform.transforms[-1]
val_transform = v2.Compose([
    v2.Resize(round(IMAGE_SIZE * 8 / 7), antialias=True),  # 224 输入时短边缩放到 256
    v2.CenterCrop((IMAGE_SIZE, IMAGE_SIZE)),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=normalization.mean, std=normalization.std),
])

train_dataset = FoodImageDataset(data_root / "training", transform=train_transform)
val_dataset = FoodImageDataset(data_root / "validation", transform=val_transform)

# train的dataloader以及val（验证集）的dataloader
train_loader = DataLoader(
    train_dataset, # 实例化训练集
    batch_size=32,
    shuffle=True,
    num_workers=0,  # 初期使用单进程加载，便于在 Windows 下调试。
)

val_loader = DataLoader(
    val_dataset, # 实例化验证集
    batch_size=32,
    shuffle=False,  # 验证不需要打乱，保持样本顺序固定。
    num_workers=0,
)
