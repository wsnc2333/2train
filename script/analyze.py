"""验证集分析：准确率、混淆矩阵、分类指标、错例及 TensorBoard。"""
import argparse
import csv
import copy
from datetime import datetime
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Ubuntu 无桌面环境也能保存图片。
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.io import decode_image
from torchvision.transforms import v2

if __package__:
    from .model import FoodResNet18
else:
    from model import FoodResNet18

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLASS_NAMES = [
    "Bread", "Dairy product", "Dessert", "Egg", "Fried food", "Meat",
    "Noodles/Pasta", "Rice", "Seafood", "Soup", "Vegetable/Fruit",
]


def classification_metrics(matrix):
    """矩阵行是真实类别，列是预测类别；不依赖额外的 sklearn 包。"""
    matrix = np.asarray(matrix)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    correct = matrix.diagonal()
    precision = np.divide(correct, predicted, out=np.zeros(len(matrix)), where=predicted != 0)
    recall = np.divide(correct, support, out=np.zeros(len(matrix)), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(len(matrix)), where=(precision + recall) != 0)
    normalized = np.divide(matrix, support[:, None], out=np.zeros(matrix.shape),
                           where=support[:, None] != 0)
    return precision, recall, f1, support, normalized


def confusion_figure(matrix, normalized=False, phase="Validation"):
    fig, ax = plt.subplots(figsize=(11, 10))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1 if normalized else None)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    names = [f"{i}: {name}" for i, name in enumerate(CLASS_NAMES)]
    ax.set_xticks(range(11), names, rotation=45, ha="right")
    ax.set_yticks(range(11), names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"{phase} confusion matrix" + (" (row normalized)" if normalized else " (counts)"))
    cutoff = float(matrix.max()) / 2
    for row in range(11):
        for col in range(11):
            value = matrix[row, col]
            text = f"{value:.0%}" if normalized else str(int(value))
            ax.text(col, row, text, ha="center", va="center", fontsize=8,
                    color="white" if value > cutoff else "black")
    fig.tight_layout()
    return fig


def mistakes_figure(mistakes, root, transform, normalization, limit=16):
    # 展示模型实际看到的中心裁剪图，便于发现预处理丢失主体的问题。
    chosen = sorted(mistakes, key=lambda row: row["confidence"], reverse=True)[:limit]
    if not chosen:
        return None
    fig, axes = plt.subplots((len(chosen) + 3) // 4, 4,
                             figsize=(16, 4 * ((len(chosen) + 3) // 4)), squeeze=False)
    mean = torch.tensor(normalization.mean)[:, None, None]
    std = torch.tensor(normalization.std)[:, None, None]
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, chosen):
        picture = transform(decode_image(str(root / row["filename"]), mode="RGB"))
        picture = (picture * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        ax.imshow(picture)
        ax.set_title(f"{row['filename']}\nTrue: {CLASS_NAMES[row['true_label']]}\n"
                     f"Pred: {CLASS_NAMES[row['predicted_label']]} ({row['confidence']:.1%})", fontsize=9)
    fig.suptitle("Highest-confidence mistakes (actual model inputs)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def select_model(state, config, requested="auto"):
    """识别新旧断点，避免把 VGG 权重加载进 ResNet；不依赖目录名称猜测。"""
    if "features.0.weight" in state and "classifier.6.weight" in state:
        inferred = "vgg16"
    elif "backbone.conv1.weight" in state and "backbone.fc.1.weight" in state:
        inferred = "resnet18"
    else:
        raise ValueError("无法识别模型权重，请使用本项目生成的 ResNet18 或 VGG16 权重")
    if config.get("model", inferred) != inferred or requested not in ("auto", inferred):
        raise ValueError(f"指定模型或配置与权重不符：权重属于 {inferred}")
    return inferred


def write_submission(path, rows):
    """课件未给出列模板：Id 保留完整文件名，Category 为预测类别，不导出真实标签。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_csv(temporary, ["Id", "Category"],
              [{"Id": row["filename"], "Category": row["predicted_label"]} for row in rows])
    temporary.replace(path)


def prediction_log_probs(model, images, hflip_tta=False):
    """返回概率的对数；TTA 平均两次 softmax 概率，不平均类别编号或 logits。"""
    logits = model(images)
    if not torch.isfinite(logits).all().item():
        raise RuntimeError("模型输出存在 NaN/Inf，停止生成报告")
    log_probs = logits.log_softmax(dim=1)
    if hflip_tta:
        flipped_logits = model(images.flip(-1))  # [B,C,H,W] 的最后一维为左右方向。
        if not torch.isfinite(flipped_logits).all().item():
            raise RuntimeError("翻转预测存在 NaN/Inf，停止生成报告")
        log_probs = torch.logaddexp(log_probs, flipped_logits.log_softmax(dim=1)) - np.log(2.0)
    return log_probs


def main(split="validation", argv=None):
    if split not in ("validation", "evaluation"):
        raise ValueError("只支持 validation 或 evaluation")
    phase = "Test" if split == "evaluation" else "Validation"
    parser = argparse.ArgumentParser(description=f"Food-11 {phase}：准确率、损失、混淆矩阵和错例")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="best_model.pth 或 last_checkpoint.pth，推荐最佳权重")
    parser.add_argument("--model", choices=["auto", "resnet18", "vgg16"], default="auto",
                        help="默认根据权重识别，旧 ResNet 命令仍可使用")
    parser.add_argument("--output", type=Path, help="仅测试集：提交 CSV 路径；默认 ans_vgg.csv / ans_ours.csv")
    parser.add_argument("--batch-size", type=int, help="默认 ResNet18=32，VGG16=8")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resize-size", type=int,
                        help="显式推理实验：仅覆盖短边 Resize，保留模型原有 CenterCrop 和标准化")
    parser.add_argument("--hflip-tta", action="store_true",
                        help="对实际输入及其水平翻转分别预测，平均两次类别概率")
    args = parser.parse_args(argv)
    if (args.batch_size is not None and args.batch_size < 1) or args.num_workers < 0:
        parser.error("batch-size 必须大于 0，num-workers 不能小于 0")
    if args.output and (split != "evaluation" or args.output.suffix.lower() != ".csv"):
        parser.error("--output 仅用于测试集，路径必须以 .csv 结尾")
    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not checkpoint_path.is_file():
        parser.error(f"找不到模型：{checkpoint_path}")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用，请检查环境或指定 --device cpu")

    # 复用项目的数据集与固定验证预处理。construct 当前会同时检查训练目录。
    if __package__:
        from .construct import FoodImageDataset, data_root, val_transform, normalization
    else:
        from construct import FoodImageDataset, data_root, val_transform, normalization
    # 测试标签从 evaluation 的文件名读取，仅用于计算指标，不作为模型输入。
    dataset = FoodImageDataset(data_root / split, transform=val_transform)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "model_state_dict" in saved:
        state, config = saved["model_state_dict"], saved["config"]
    else:
        state = saved
        config_path = checkpoint_path.parent / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    if config.get("num_classes", 11) != 11:
        parser.error("本分析脚本只适用于 Food-11 的 11 类模型")
    if config.get("val_transform") and config["val_transform"] != repr(val_transform):
        parser.error("当前验证预处理与训练记录不一致，请恢复该模型训练时的 IMAGE_SIZE / Normalize 等设置")
    if not config.get("val_transform"):
        print("提示：缺少训练时的验证预处理记录，使用当前 construct.py 的 val_transform。", flush=True)
    baseline_transform = repr(val_transform)
    if args.resize_size is not None:
        if (not isinstance(val_transform, v2.Compose) or len(val_transform.transforms) < 2
                or not isinstance(val_transform.transforms[0], v2.Resize)
                or not isinstance(val_transform.transforms[1], v2.CenterCrop)):
            parser.error("--resize-size 要求当前验证预处理以 Resize、CenterCrop 开头")
        if args.resize_size < max(val_transform.transforms[1].size):
            parser.error("--resize-size 不得小于中心裁剪尺寸")
        # 先核对原配置，再显式覆盖实验参数；不修改 construct 的全局变换。
        val_transform = copy.deepcopy(val_transform)
        original_resize = val_transform.transforms[0]
        val_transform.transforms[0] = v2.Resize(args.resize_size,
            interpolation=original_resize.interpolation, antialias=original_resize.antialias)
        dataset.transform = val_transform
    try:
        model_name = select_model(state, config, args.model)
    except ValueError as exc:
        parser.error(str(exc))
    if model_name == "vgg16":
        if __package__:
            from .model_VGG16 import build_vgg16
        else:
            from model_VGG16 import build_vgg16
        model = build_vgg16(num_classes=11, dropout=config.get("dropout", 0.5))
    else:
        model = FoodResNet18(num_classes=11, dropout=config.get("dropout", 0.2))
    model.load_state_dict(state)
    del saved, state
    model.to(device).eval()  # 关闭 Dropout，并使用 BatchNorm 的运行统计量。
    batch_size = args.batch_size or (8 if model_name == "vgg16" else 32)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda")
    matrix = np.zeros((11, 11), dtype=np.int64)
    rows = []
    loss_sum = 0.0
    print(f"Model: {model_name}\nCheckpoint: {checkpoint_path}\nDevice: {device}\n{phase} samples: {len(dataset)}", flush=True)
    print(f"Resize override: {args.resize_size} | Horizontal-flip TTA: {args.hflip_tta}", flush=True)
    with torch.inference_mode():
        for batch_index, (images, labels) in enumerate(loader, start=1):
            images = images.to(device, non_blocking=True)
            targets = labels.to(device, non_blocking=True)
            log_probs = prediction_log_probs(model, images, args.hflip_tta)
            loss_sum += torch.nn.functional.nll_loss(log_probs, targets, reduction="sum").item()
            confidence, predictions = log_probs.exp().max(dim=1)
            start = len(rows)
            for offset, (label, predicted, score) in enumerate(zip(labels.tolist(), predictions.cpu().tolist(), confidence.cpu().tolist())):
                matrix[label, predicted] += 1
                rows.append({"filename": Path(dataset.image_paths[start + offset]).name,
                             "true_label": label, "predicted_label": predicted,
                             "confidence": score, "correct": label == predicted})
            if batch_index % 25 == 0 or batch_index == len(loader):
                print(f"{phase}: {batch_index}/{len(loader)} batches", flush=True)

    precision, recall, f1, support, normalized = classification_metrics(matrix)
    accuracy = float(matrix.trace() / matrix.sum())
    # 每次分析独立输出，避免覆盖历史结果或混入训练曲线。
    name = f"{split}_{checkpoint_path.parent.name}_{checkpoint_path.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    report_dir = PROJECT_ROOT / "reports" / name
    log_dir = PROJECT_ROOT / "runs" / f"analysis_{name}"
    report_dir.mkdir(parents=True)
    per_class = [{"class_id": i, "class_name": name, "support": int(support[i]),
                  "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
                 for i, name in enumerate(CLASS_NAMES)]
    metrics = {"checkpoint": str(checkpoint_path), "model": model_name, "split": split, "samples": len(rows),
               "loss": loss_sum / len(rows), "accuracy": accuracy,
               "macro_f1": float(f1.mean()), "weighted_f1": float(np.average(f1, weights=support)),
               "class_names": CLASS_NAMES, "per_class": per_class,
               "val_transform": repr(val_transform), "baseline_val_transform": baseline_transform,
               "resize_size_override": args.resize_size, "hflip_tta": args.hflip_tta,
               "torch_version": str(torch.__version__),
               "zero_division": 0, "device": str(device)}
    (report_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ["filename", "true_label", "predicted_label", "confidence", "correct"]
    write_csv(report_dir / "predictions.csv", fields, rows)
    if split == "evaluation":
        filename = "ans_vgg.csv" if model_name == "vgg16" else "ans_ours.csv"
        submission_path = args.output.expanduser().resolve() if args.output else PROJECT_ROOT / filename
        write_submission(submission_path, rows)
        # 每次报告也留一份快照，后续测试覆盖根目录文件时仍能追溯来源。
        write_submission(report_dir / filename, rows)
        print(f"Submission: {submission_path} ({len(rows)} rows, Id=filename, Category=prediction)", flush=True)
    mistakes = sorted([row for row in rows if not row["correct"]], key=lambda row: row["confidence"], reverse=True)
    write_csv(report_dir / "mistakes.csv", fields, mistakes)
    write_csv(report_dir / "per_class.csv", list(per_class[0]), per_class)
    with (report_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true_class / predicted_class"] + list(range(11)))
        writer.writerows([[i] + matrix[i].tolist() for i in range(11)])
    with SummaryWriter(str(log_dir)) as writer:
        for key in ("accuracy", "loss", "macro_f1", "weighted_f1"):
            writer.add_scalar(f"{phase}/{key}", metrics[key], 0)
        writer.add_text("Analysis/checkpoint", str(checkpoint_path), 0)
        for row in per_class:
            writer.add_scalar(f"Recall/{row['class_id']}_{row['class_name']}", row["recall"], 0)
        for filename, values, is_normalized in [
            ("confusion_matrix", matrix, False), ("confusion_matrix_normalized", normalized, True),
        ]:
            fig = confusion_figure(values, is_normalized, phase)
            fig.savefig(report_dir / f"{filename}.png", dpi=160)
            writer.add_figure(f"{phase}/{filename}", fig, 0)
            plt.close(fig)
        fig = mistakes_figure(mistakes, Path(dataset.root_dir), val_transform, normalization)
        if fig is not None:
            fig.savefig(report_dir / "mistakes.png", dpi=140)
            writer.add_figure(f"{phase}/mistakes", fig, 0)
            plt.close(fig)
    print(f"\n{phase} loss: {metrics['loss']:.4f} | Accuracy: {accuracy:.2%} | Macro F1: {metrics['macro_f1']:.4f}")
    for row in per_class:
        print(f"{row['class_id']:2d} {row['class_name']:16s} support={row['support']:4d} "
              f"precision={row['precision']:.2%} recall={row['recall']:.2%} F1={row['f1']:.4f}")
    print(f"\nReports: {report_dir}\nTensorBoard: {log_dir}")
    return {"metrics": metrics, "report_dir": str(report_dir)}


if __name__ == "__main__":
    main()
