import torch
from torch import nn
from torchvision.models import resnet18



class FoodResNet18(nn.Module):
    def __init__(self,num_classes=11,dropout = 0.2):
        super().__init__()

        self.backbone = resnet18(weights = None)#不使用预训练参数
        feature_dim = self.backbone.fc.in_features

        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim, num_classes),
        )#输出改为11类


    def forward(self, images):
        return self.backbone(images)#前向传播



#只是测试输入输出 
if __name__ == "__main__":
    model = FoodResNet18(num_classes=11, dropout=0.2)
    model.eval()
    example_images = torch.randn(2, 3, 224, 224)#生成俩随机图片
    with torch.inference_mode():
        outputs = model(example_images)
    print("输入:",example_images.shape)
    print("输出:",outputs.shape)#应该输出(2,11)