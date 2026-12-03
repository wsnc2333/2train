import torch
from torchvision.transforms import v2

# 224 是本次选择的输入尺寸，后续可根据显存和验证结果调整。
IMAGE_SIZE = 224

train_transform = v2.Compose([
    # 随机裁剪缩放尺寸，同时各图片尺寸一致
    # 裁剪区域至少占原图面积的 70%，减少丢失食物主体的风险。
    # scale 表示面积比例，ratio 表示裁剪区域的宽高比。
    v2.RandomResizedCrop(
        size=(IMAGE_SIZE, IMAGE_SIZE), scale=(0.7, 1.0), ratio=(0.8, 1.25),
        antialias=True,
    ),

    # 随机水平反转
    v2.RandomHorizontalFlip(p=0.5),

    # 随机上下反转 
    # 先采用较低概率：杯装、碗装食物倒置后可能不符合实际场景。
    # 保留这项设计，后续通过可视化和验证集结果判断是否需要移除。
    v2.RandomVerticalFlip(p=0.2),
 
    # 随机旋转
    # 在 -15 到 15 度间随机旋转，模拟小幅拍摄角度变化。
    v2.RandomRotation(degrees=15),


    # 上面三项很容易理解，我们不希望模型看到图片稍有变化就不认了

    #我认为不必做颜色上的延拓和增强，我们难以想象一个蓝色的草莓或者青色的鸡蛋，而食物的识别颜色理应符合现实

    # 但是光照层面可以泛化处理 光照等微小扰动也十分影响模型性能
    # 只启用亮度、对比度扰动，其系数分别在 [0.8, 1.2] 内随机选择。
    # 不改变色相与饱和度；是否改善性能仍需后续实验验证。
    v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0, hue=0),

    # 张量化 + 归一化
    # decode_image 已返回 uint8 张量，无需再调用 ToTensor。
    # 先将 [0,255] 转为 float32 的 [0,1]，再逐通道做 (x - mean) / std。
    v2.ToDtype(torch.float32, scale=True),
    # 以下为 ImageNet 的统计参数，便于配合常见的 ImageNet 预训练权重；
    # 并非 Food-11 的实测值，使用其他权重时须核对其预处理要求。
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),


])

# 保留原来的变量名，已有的导入方式仍可使用。
transforms = train_transform
