# Food-11 分类训练

## Ubuntu 命令行准备

将仓库克隆或上传到服务器后，在项目根目录执行（无需 VNC）：

```bash
bash setup_ubuntu.sh --download
source .venv/bin/activate
python script/train.py --smoke-test
python script/train.py
```

脚本支持 Ubuntu x86_64、Python 3.10–3.13。默认检测 NVIDIA 驱动，在项目内
创建 `.venv`，安装 PyTorch 2.7.1、torchvision 0.22.1 和其他依赖。
驱动显示 CUDA >= 12.8 时选择 cu128，否则要求至少 11.8 并选择 cu118。
这是保守的自动选择规则；显卡是否支持最终以实际前向/反向检查为准。
脚本不升级驱动、不安装 CUDA Toolkit。缺少系统 Python / venv 时通过 apt
补齐，普通用户可能需要输入 sudo 密码。Python 包安装到 `.venv`；已有环境
会复用，并按指定版本调整依赖。实际版本保存到 `tmp/ubuntu-environment.txt`。

脚本验证 JPEG 解码、数据增强、模型前向/反向和 TensorBoard 写入，不开始正式训练。
仅配置环境：`bash setup_ubuntu.sh`。仅用 CPU：`bash setup_ubuntu.sh --cpu`。
指定已有 Python：`PYTHON_BIN=/usr/bin/python3.11 bash setup_ubuntu.sh`。

## 命令行下载数据

配置环境后，可独立下载：

```bash
source .venv/bin/activate
python download_food11.py
```

使用 Kaggle 官方 `kagglehub.dataset_download("vermaavi/food11")`，整理到
`data/food11/{training,validation,evaluation}`。不额外复制嵌套的重复划分；
Kaggle 缓存仍占磁盘空间。建议为环境、数据和缓存预留至少 15 GB 空间。
自动检查图片数量（9866 / 3430 / 3347）、文件名标签和完整解码。
已有 `data/food11` 时只检查，不覆盖。

如果 Kaggle 要求认证，在终端输入已有的 Kaggle API token：

```bash
python -c "import kagglehub; kagglehub.login()"
python download_food11.py
```

开发时旧 REST 直链在本机返回 404，未完成新的全量下载；脚本使用官方客户端。
若服务器也不能访问源站，可将此前下载的数据通过 scp 上传；认证不能保证修复 404。
以下在 Windows 本地终端的项目根目录执行：

```powershell
scp -P 25520 -r data/food11 vipuser@223.109.239.11:~/food11-upload
```

然后在 Ubuntu 项目根目录执行：

```bash
source .venv/bin/activate
python download_food11.py --source ~/food11-upload
```

## TensorBoard

服务器项目根目录的另一个终端：

```bash
source .venv/bin/activate
tensorboard --logdir runs --host 127.0.0.1 --port 6006
```

本地终端建立转发后访问 `http://127.0.0.1:16006`：

```bash
ssh -p 25520 -L 16006:127.0.0.1:6006 vipuser@223.109.239.11
```

模型保存在 `checkpoints/<运行名称>/`。

## 实验 A：降低学习率并余弦衰减

同步新版 `script/train.py` 后，在服务器执行：

```bash
cd ~/2train
source .venv/bin/activate
python script/train.py \
  --resume checkpoints/resnet18_20261204_151233_251195/last_checkpoint.pth \
  --experiment-a \
  --epochs 90
```

从第 60 轮完整断点恢复模型、AdamW 动量与随机状态，第 61–90 轮共新增 30 轮。
恢复优化器后再将学习率覆盖为 0.0003，并按 epoch 余弦下降；第 90 轮实际使用
0.00001。其余设置沿用断点，并核对当前增强、验证预处理和 batch size 是否一致。
省略 `--epochs` 时，实验 A 默认在所给断点上新增 30 轮。

日志和模型另存到 `runs/experiment_a_resnet18_<时间>/` 和
`checkpoints/experiment_a_resnet18_<时间>/`，原目录不变。新目录的 `best_model.pth`
是新增轮数中的最佳权重；原实验 78.66% 的最佳权重仍在原目录，最终比较两者。
`config.json` 记录父实验路径、原最佳准确率、调度器参数。
终端和 TensorBoard 的 `LearningRate` 都记录该轮实际使用的学习率。

实验 A 若中断，使用新目录的完整断点恢复；不要再次加 `--experiment-a`，否则会
另开实验并重置衰减计划：

```bash
python script/train.py --resume checkpoints/experiment_a_resnet18_实际时间/last_checkpoint.pth
```

普通恢复会读取原定的目标轮数和调度器状态。对于已有余弦实验，不允许普通恢复时
改变目标轮数，避免无意改变实验或使学习率在最低点后反弹。

## 实验 B：训练标签平滑

先同步新版 `script/train.py`，在服务器项目根目录执行：

```bash
cd ~/2train
source .venv/bin/activate
python script/train.py \
  --resume checkpoints/resnet18_20261204_151233_251195/last_checkpoint.pth \
  --experiment-b \
  --epochs 90
```

与实验 A 从同一个第 60 轮断点开始，训练第 61–90 轮，学习率从 0.0003
余弦衰减到 0.00001。仅训练交叉熵增加 `label_smoothing=0.1`，验证仍使用
普通交叉熵，其他设置沿用断点。A、B 的训练损失定义不同，不能直接比较数值；
使用验证准确率和验证损失比较效果。

结果写入新的 `checkpoints/experiment_b_resnet18_<时间>/` 和对应 `runs/`
目录，不覆盖原模型或实验 A。若中断，使用 B 目录中的 `last_checkpoint.pth`
通过 `--resume` 恢复，不再加 `--experiment-b`，即可继续原调度计划和标签平滑设置。

## 实验 C：从 B 最佳权重开始加入 MixUp

先将新版 `script/train.py` 同步到服务器，再执行：

```bash
cd ~/2train
source .venv/bin/activate
python script/train.py \
  --experiment-c \
  --init-weights checkpoints/experiment_b_resnet18_20261206_230854_544674/best_model.pth \
  --epochs 20
```

加载自己训练的 B 最佳权重，同目录的 `config.json` 用于继承模型、增强和批次设置。
重新建立 AdamW（不恢复 B 最后一轮的动量），新增 20 轮，C 的轮次从 1 开始。
学习率从 0.0001 余弦下降到 0.00001。每个训练 batch 应用 `v2.MixUp(alpha=0.2)`，
保留 B 的标签平滑 0.1 和其他设置。验证与测试不使用 MixUp，验证损失仍为普通交叉熵。

MixUp 把两张图片及其标签按相同比例混合，标签为 `[batch_size, 11]` 的概率分布。
交叉熵直接接收软标签；训练指标按预测类别在混合标签中的权重计分，在终端显示
`MixUp weighted Acc`，在 TensorBoard 记录为 `MixUpAccuracy/train`，不能直接与 A、B
的普通训练准确率比较。模型选择仍依据普通验证准确率。

结果存入独立的 `checkpoints/experiment_c_resnet18_<时间>/` 和对应日志目录。
父模型保留，新目录中的最佳模型只比较 C 的新增轮次，效果需与 B 比较。
中断后使用 C 自己的完整断点恢复，保留 MixUp、优化器、随机状态及调度器进度：

```bash
python script/train.py --resume checkpoints/experiment_c_resnet18_实际时间/last_checkpoint.pth
```

恢复时不要再次加 `--experiment-c` 或 `--init-weights`。预测仍使用原有 `test.py`。

## 错例诊断：原图、中心裁剪与完整画面对照

将 `script/diagnose_mistakes.py` 同步到服务器后，在项目根目录执行：

```bash
source .venv/bin/activate
python script/diagnose_mistakes.py \
  --checkpoint checkpoints/experiment_c_resnet18_20261207_000537_325412/best_model.pth \
  --classes 0 1 2 \
  --per-class 20 \
  --correct-per-class 3
```

默认对整个 validation 集分别使用实际 `Resize + CenterCrop` 和保持宽高比缩放后补边进行预测，
不训练、不修改原图、不覆盖已有提交。后者用近似训练均值作为补边颜色，属于诊断对照，
不会替换项目的验证预处理。`--classes` 只控制画图类别，不缩小统计范围。
默认抽取面包、乳制品、甜点每类最多 20 张中心裁剪错例及 3 张正确样本，随机种子为 42。
不依赖已有 `mistakes.csv`，避免旧报告与模型不匹配；需保留 training、validation 目录。

输出到新的 `reports/diagnosis_<模型目录>_<时间>/`：

- `page_001.png` 等：每页 4 行，每行依次为原图、实际验证输入、完整画面补边；
  原图红框表示中心裁剪范围，后两列标注预测类别、softmax 分数与对错。英文标题方便 Ubuntu 显示。
- `summary.json`：完整验证集及各类别的两种准确率，以及错→对、对→错、均正确、均错误数量。
- `comparisons.csv`：全部验证图片的两种预测，方便按转变类型筛选。
- `manual_review.csv`：图中样本的页码与行号，以及待填写的主体裁剪、多食物/歧义、
  模糊遮挡、疑似标签问题和备注栏。可在空栏填 yes/no/uncertain。
- `confusion_center.png` / `confusion_full.png`：两种预处理的混淆矩阵，行是真实类别。

`--rows-per-page 2` 可减小单张图的高度；`--classes 0 1 2 3 4 5 6 7 8 9 10`
展示所有类别；`--device cpu` 可强制 CPU；`--output-dir` 指定不存在的新目录。
Windows 上使用同一条 Python 命令（写在一行），不执行 `source`，替换成本机存在的模型路径。

这些图片复现的是确定性的验证输入，不是历史训练中的随机增强。补边预测变正确仅是裁剪影响的线索：
物体尺度、背景、补边也同时改变，因此不能自动把错例归因于裁剪或判定标签错误。

## 验证集推理设置对照：3 个缩放尺寸 × 水平翻转

同步 `script/analyze.py` 与 `script/sweep_inference.py` 后，在服务器执行：

```bash
cd ~/2train
source .venv/bin/activate
python script/sweep_inference.py \
  --checkpoint checkpoints/experiment_c_resnet18_20261207_000537_325412/best_model.pth
```

一次比较短边 Resize 232 / 240 / 256、中心裁剪 224 的单次预测与水平翻转 TTA，
共六组。TTA 对当前裁剪后的输入及左右翻转分别预测，平均两次 softmax 概率。
全部使用 validation，不训练、不修改模型和 `construct.py`，不覆盖测试提交。
先核对原有验证预处理与模型配置一致，再显式覆盖 Resize 实验参数。

终端打印对比表，汇总保存在 `reports/inference_sweep_<模型目录>_<时间>/`
的 `comparison.csv`、`summary.json`；各组详细分析另存独立报告目录，路径列在汇总中。
按验证准确率选择，平局优先单次预测，再比较验证损失。

单独验证某个设置可用：

```bash
python script/analyze.py --checkpoint checkpoints/模型目录/best_model.pth --resize-size 240 --hflip-tta
```

固定方案后，`script/test.py` 也接受 `--resize-size` 与 `--hflip-tta`，用于最终测试。
不传新参数时保持原有行为；测试 TTA 的 loss 为平均预测概率的负对数似然。

## 验证集分析（课件任务点 5）

在项目根目录运行，替换为本次训练的实际权重路径：

```bash
python script/analyze.py --checkpoint checkpoints/你的运行目录/best_model.pth
```

自动选择 GPU，也可加 `--device cpu`。使用模型训练时相同的验证预处理、
`eval()` 和 `inference_mode()`；不更新模型、不使用随机训练增强。
支持最佳权重和完整断点，推荐 `best_model.pth`。当前复用的 `construct.py`
会同时创建训练、验证数据集，因此须保留项目的 training 和 validation 目录。

结果保存在独立的 `reports/<运行名称>/`：

- `metrics.json`：验证损失、准确率、macro/weighted F1 及本次分析信息。
- `confusion_matrix.png` / `.csv`：混淆矩阵原始数量；行是真实类别，列是预测类别。
- `confusion_matrix_normalized.png`：按真实类别归一化，对角线是各类别召回率。
- `per_class.csv`：每类样本量、precision、recall、F1；零分母时记为 0。
- `predictions.csv`：全部验证样本的文件名、真实/预测标签、softmax 分数与是否正确。
- `mistakes.csv`：按预测分数降序排列的全部错例。
- `mistakes.png`：最多 16 张高分错例，展示模型实际看到的预处理图片。

同时写入 `runs/analysis_<运行名称>/`，现有 TensorBoard 可查看标量和图片。
单次分析只有一个标量点，不形成训练曲线。预测分数不等同于经过校准的正确概率。
这里的 `predictions.csv` 是验证集分析文件，不是任务点 6 的测试集 `ans_ours.csv`。

## 测试集准确率

模型确定后，在项目根目录运行（服务器现有运行目录示例）：

```bash
python script/test.py --checkpoint checkpoints/resnet18_20261204_151233_251195/best_model.pth
```

`test.py` 固定评估 `data/food11/evaluation`，复用分析脚本的固定预处理与
指标计算。文件名中的 0–10 类别编号是真实标签，只参与指标计算，不输入模型。
当前版本数据应有 3347 张测试图片。缺少标签的其他测试集不能直接用此脚本算准确率。
支持 `--device cpu`、`--batch-size 32`、`--num-workers 0`，以及完整断点文件。

终端显示测试损失、准确率和各类别指标；报告保存到 `reports/evaluation_.../`，
文件种类与验证分析一致。TensorBoard 运行目录以 `analysis_evaluation_` 开头，
指标使用 `Test/accuracy` 等标签，避免与验证结果混淆。原有 `analyze.py` 仍评估验证集。
调参依据验证集，测试结果用于最终报告；测试预测明细为报告中的 `predictions.csv`，
同时生成项目根目录的 `ans_ours.csv`（ResNet）或 `ans_vgg.csv`（VGG16）。
`--model auto` 为默认值，会根据权重识别架构；也可显式指定 `--model resnet18`
或 `--model vgg16`，若指定架构与权重不符会报错。

## VGG16（课件任务点 7、8）

使用标准 D 配置：13 个卷积层 + 3 个全连接层，不加 BatchNorm，最后输出 11 类。
不使用预训练权重，全部参数训练。原文件中的 `freeze_features=True` 已修正：
冻结随机初始化的卷积层会使特征提取器无法学习。分类器保留两个 Dropout(0.5)。
`model_VGG16.py` 保留 `build_vgg16` 函数，但明确拒绝启用预训练或冻结特征层。

在 Ubuntu 项目根目录依次执行：

```bash
cd ~/2train
source .venv/bin/activate

# 按题目要求打印结构，同时检查输入 [1,3,224,224] -> 输出 [1,11]
python script/model_VGG16.py

# 可选：用每类两张图片跑一轮检查流程，结果不能用于正式实验
python script/train_VGG16.py --smoke-test

# 正式从零训练；默认 batch size=8、SGD(lr=0.01, momentum=0.9)
python script/train_VGG16.py --epochs 30 --batch-size 8

# 验证集分析（替换为正式训练打印的实际目录，勿选 smoke_vgg16）
python script/analyze.py --model vgg16 --checkpoint checkpoints/vgg16_实际时间/best_model.pth

# 测试准确率、混淆矩阵，并导出项目根目录的 ans_vgg.csv
python script/test.py --model vgg16 --checkpoint checkpoints/vgg16_实际时间/best_model.pth

# 从 VGG 的完整断点继续训练到总共 40 轮
python script/train_VGG16.py --resume checkpoints/vgg16_实际时间/last_checkpoint.pth --epochs 40
```

独立训练脚本复用现有数据增强和验证预处理。SGD 权重衰减为 0.0005，StepLR
每 10 轮将学习率乘 0.1，默认训练 30 轮。这些是起始实验参数，不保证达到某一准确率。
日志在 `runs/vgg16_<时间>/`，权重、完整断点、配置和 `model_structure.txt` 在
`checkpoints/vgg16_<时间>/`。支持 TensorBoard、断点恢复和最佳模型保存。
续训时沿用保存的批次大小、优化器和调度器；不要传入 ResNet 的断点。
标准 VGG16 的权重约 537 MB，带 SGD 动量的完整断点约 1.1 GB，需预留磁盘空间。
若显存不足，可在新训练时用 `--batch-size 4`；评估也支持该选项。

CSV 目前采用明确约定的两列（截图只规定文件名，未给列模板）：

```csv
Id,Category
0_0.jpg,3
0_1.jpg,0
```

`Id` 是完整测试图片文件名，`Category` 是预测类别 0–10，不含真实标签或置信度。
按文件名字典序排列，每张图片一行，完整数据集应有 3347 行加表头。
若老师另有编号或列名模板，需要按模板调整；不要把此约定视为已确认的评分格式。
可加 `--output reports/my_vgg_predictions.csv` 指定导出位置，现有文件会替换；
每次分析的报告目录也保留一份 CSV 快照用于追溯。

## 官方参考

- [PyTorch 安装命令](https://pytorch.org/get-started/previous-versions/)
- [KaggleHub 下载与认证](https://github.com/Kaggle/kagglehub)
- [torchvision VGG 官方实现](https://docs.pytorch.org/vision/0.22/_modules/torchvision/models/vgg.html)
