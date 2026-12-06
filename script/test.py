"""在带标签的 evaluation 测试集上评估指定模型，不训练或选择模型。

项目根目录运行：
python script/test.py --checkpoint checkpoints/运行目录/best_model.pth
python script/test.py --model vgg16 --checkpoint checkpoints/VGG运行目录/best_model.pth

测试与验证使用相同的固定预处理和指标实现；数据划分固定为 evaluation。
本项目的测试图片文件名包含真实类别，可用于计算准确率。
同时生成 ans_vgg.csv 或 ans_ours.csv（仅含文件名和预测标签），可用 --output 指定路径。
"""
if __package__:
    from .analyze import main
else:
    from analyze import main


if __name__ == "__main__":
    main(split="evaluation")
