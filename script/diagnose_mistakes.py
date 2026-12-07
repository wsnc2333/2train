"""验证集错例诊断：原图 / 实际中心裁剪 / 完整画面补边；不修改图片或训练模型。"""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.io import decode_image
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F

if __package__:
    from .analyze import CLASS_NAMES, select_model, write_csv, confusion_figure
    from .model import FoodResNet18
else:
    from analyze import CLASS_NAMES, select_model, write_csv, confusion_figure
    from model import FoodResNet18

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class FullFrameTransform:
    """保持宽高比缩小/放大至正方形内，再用近似训练均值补边，不裁去内容。"""
    def __init__(self, size, normalization):
        self.size = size
        self.fill = tuple(round(float(x) * 255) for x in normalization.mean)
        self.normalize = normalization

    def __call__(self, image):
        height, width = image.shape[-2:]
        scale = self.size / max(height, width)
        new_h = max(1, min(self.size, round(height * scale)))
        new_w = max(1, min(self.size, round(width * scale)))
        resized = F.resize(image, [new_h, new_w], antialias=True)
        canvas = torch.tensor(self.fill, dtype=image.dtype, device=image.device)[:, None, None]
        canvas = canvas.expand(3, self.size, self.size).clone()
        top, left = (self.size - new_h) // 2, (self.size - new_w) // 2
        canvas[:, top:top + new_h, left:left + new_w] = resized
        return self.normalize(F.to_dtype(canvas, torch.float32, scale=True))


class PairedInputs(Dataset):
    def __init__(self, paths, labels, baseline, full_frame):
        self.paths, self.labels = paths, labels
        self.baseline, self.full_frame = baseline, full_frame

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        original = decode_image(str(self.paths[index]), mode="RGB")
        return self.baseline(original), self.full_frame(original), self.labels[index]


def summarize(rows):
    total = len(rows)
    counts = {name: 0 for name in ("wrong_to_right", "right_to_wrong", "both_right", "both_wrong")}
    for row in rows:
        counts[row["transition"]] += 1
    return {"samples": total,
            "center_accuracy": sum(r["center_correct"] for r in rows) / total if total else None,
            "full_frame_accuracy": sum(r["full_correct"] for r in rows) / total if total else None,
            **counts}


def choose_examples(rows, classes, per_class, correct_per_class, seed):
    """按真实类别随机抽样；同时保留正确样本，避免只看高置信度错误。"""
    rng = random.Random(seed)
    chosen = []
    for label in classes:
        for correct, limit in ((False, per_class), (True, correct_per_class)):
            candidates = [r for r in rows if r["true_label"] == label and r["center_correct"] == correct]
            chosen.extend(rng.sample(candidates, min(limit, len(candidates))))
    return chosen


def display_tensor(tensor, normalization):
    mean = torch.tensor(normalization.mean)[:, None, None]
    std = torch.tensor(normalization.std)[:, None, None]
    return (tensor.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def diagnostic_figure(rows, root, baseline, full_frame, normalization):
    fig, axes = plt.subplots(len(rows), 3, figsize=(14, 4 * len(rows)), squeeze=False)
    for axes_row, row in zip(axes, rows):
        original = decode_image(str(root / row["filename"]), mode="RGB")
        center, full = baseline(original), full_frame(original)
        axes_row[0].imshow(original.permute(1, 2, 0).numpy())
        # 将中心裁剪边界映射回原图，仅用于帮助定位；实际输入以第二列为准。
        resized = baseline.transforms[0](original)
        h, w = resized.shape[-2:]
        crop_h, crop_w = center.shape[-2:]
        top, left = round((h - crop_h) / 2), round((w - crop_w) / 2)
        original_h, original_w = original.shape[-2:]
        axes_row[0].add_patch(Rectangle(
            (left * original_w / w - 0.5, top * original_h / h - 0.5),
            crop_w * original_w / w, crop_h * original_h / h,
            fill=False, edgecolor="red", linewidth=1.8))
        axes_row[0].set_title(f"{row['filename']} | True: {CLASS_NAMES[row['true_label']]}\n"
                              f"Original {original_w} x {original_h}; red = crop region", fontsize=10)
        for ax, image, key, name in ((axes_row[1], center, "center", "Actual validation input"),
                                     (axes_row[2], full, "full", "Full frame + padding (comparison)")):
            ax.imshow(display_tensor(image, normalization))
            pred, score = row[f"{key}_prediction"], row[f"{key}_confidence"]
            ax.set_title(f"{name}\nPred: {CLASS_NAMES[pred]} | softmax: {score:.1%}\n"
                         f"{'Correct' if row[f'{key}_correct'] else 'Wrong'}", fontsize=10,
                         color="darkgreen" if row[f"{key}_correct"] else "darkred")
        for ax in axes_row:
            ax.axis("off")
    fig.suptitle("Validation diagnosis | A prediction change alone does not prove the cause", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--classes", type=int, nargs="+", default=[0, 1, 2],
                        help="需要画图的真实类别，默认 0 1 2；统计始终覆盖整个验证集")
    parser.add_argument("--per-class", type=int, default=20, help="每类最多抽取多少张中心裁剪错例")
    parser.add_argument("--correct-per-class", type=int, default=3, help="每类额外抽取正确样本作对照")
    parser.add_argument("--rows-per-page", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", type=Path, help="新建的报告目录，不允许覆盖已有目录")
    args = parser.parse_args()
    if (args.per_class < 1 or args.correct_per_class < 0 or args.rows_per_page < 1
            or args.batch_size < 1 or args.num_workers < 0 or any(x not in range(11) for x in args.classes)):
        parser.error("请检查类别编号、样本数量、batch-size 和 num-workers")
    args.classes = list(dict.fromkeys(args.classes))
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用，请指定 --device cpu")
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        parser.error(f"找不到模型：{checkpoint}")
    # 复用实际验证流程；construct 当前也会检查 training 目录，需保留项目数据结构。
    if __package__:
        from .construct import FoodImageDataset, data_root, val_transform, normalization
    else:
        from construct import FoodImageDataset, data_root, val_transform, normalization
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "model_state_dict" in saved:
        state, config = saved["model_state_dict"], saved["config"]
    else:
        config_path = checkpoint.parent / "config.json"
        if not config_path.is_file():
            parser.error("最佳权重同目录缺少 config.json，无法核对实际验证预处理")
        state, config = saved, json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("val_transform") != repr(val_transform):
        parser.error("当前验证预处理与模型记录不一致或缺少记录，不能声称复现原输入")
    transforms = val_transform.transforms
    expected = (v2.Resize, v2.CenterCrop, v2.ToDtype, v2.Normalize)
    if len(transforms) != 4 or not all(isinstance(t, cls) for t, cls in zip(transforms, expected)):
        parser.error("本诊断脚本要求当前验证流程为 Resize、CenterCrop、ToDtype、Normalize")
    size = transforms[1].size
    if size[0] != size[1] or config.get("num_classes", 11) != 11:
        parser.error("本脚本要求正方形输入和 Food-11 的 11 类输出")
    model_name = select_model(state, config)
    if model_name == "vgg16":
        if __package__:
            from .model_VGG16 import build_vgg16
        else:
            from model_VGG16 import build_vgg16
        model = build_vgg16(num_classes=11, dropout=config.get("dropout", 0.5))
    else:
        model = FoodResNet18(num_classes=11, dropout=config.get("dropout", 0.2))
    model.load_state_dict(state)
    del state, saved
    model.to(device).eval()
    dataset = FoodImageDataset(data_root / "validation")
    full_frame = FullFrameTransform(size[0], normalization)
    paired = PairedInputs(dataset.image_paths, dataset.labels, val_transform, full_frame)
    loader = DataLoader(paired, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    output = (args.output_dir.expanduser().resolve() if args.output_dir else
              PROJECT_ROOT / "reports" / f"diagnosis_{checkpoint.parent.name}_{stamp}")
    if output.exists():
        parser.error(f"输出目录已存在，请换新路径：{output}")
    rows = []
    print(f"Model: {model_name} | Device: {device} | Validation samples: {len(dataset)}", flush=True)
    with torch.inference_mode():
        for batch_index, (center, full, labels) in enumerate(loader, 1):
            predictions = []
            for inputs in (center, full):
                logits = model(inputs.to(device))
                if not torch.isfinite(logits).all().item():
                    raise RuntimeError("输出存在 NaN/Inf，停止诊断")
                confidence, predicted = logits.softmax(1).max(1)
                predictions.append((predicted.cpu().tolist(), confidence.cpu().tolist()))
            start = len(rows)
            for offset, label in enumerate(labels.tolist()):
                center_pred, center_score = predictions[0][0][offset], predictions[0][1][offset]
                full_pred, full_score = predictions[1][0][offset], predictions[1][1][offset]
                a, b = center_pred == label, full_pred == label
                transition = ("both_right" if b else "right_to_wrong") if a else (
                    "wrong_to_right" if b else "both_wrong")
                rows.append(dict(filename=Path(dataset.image_paths[start + offset]).name, true_label=label,
                                 center_prediction=center_pred, center_confidence=center_score, center_correct=a,
                                 full_prediction=full_pred, full_confidence=full_score, full_correct=b,
                                 transition=transition))
            if batch_index % 25 == 0 or batch_index == len(loader):
                print(f"Compare: {batch_index}/{len(loader)} batches", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    summary = {"checkpoint": str(checkpoint), "split": "validation", "model": model_name,
               **summarize(rows), "per_class": [dict(class_id=i, class_name=CLASS_NAMES[i],
                   **summarize([r for r in rows if r["true_label"] == i])) for i in range(11)],
               "val_transform": repr(val_transform), "comparison": "aspect-ratio preserving resize + centered padding",
               "padding_rgb": full_frame.fill, "image_size": size[0], "seed": args.seed,
               "plot_classes": args.classes, "per_class_limit": args.per_class,
               "correct_per_class_limit": args.correct_per_class,
               "caution": "Changes in scale, padding and context can affect predictions; this is not proof of cropping causality."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(output / "comparisons.csv", list(rows[0]), rows)
    selected = choose_examples(rows, args.classes, args.per_class, args.correct_per_class, args.seed)
    review = []
    for index, row in enumerate(selected):
        review.append({**row, "page": f"page_{index // args.rows_per_page + 1:03d}.png",
                       "row_in_page": index % args.rows_per_page + 1,
                       "subject_cropped": "", "ambiguous_or_multiple_foods": "",
                       "blur_or_occlusion": "", "suspected_label_issue": "", "notes": ""})
    if review:
        write_csv(output / "manual_review.csv", list(review[0]), review)
    for start in range(0, len(selected), args.rows_per_page):
        fig = diagnostic_figure(selected[start:start + args.rows_per_page], data_root / "validation",
                                val_transform, full_frame, normalization)
        fig.savefig(output / f"page_{start // args.rows_per_page + 1:03d}.png", dpi=120)
        plt.close(fig)
    for key in ("center", "full"):
        matrix = np.zeros((11, 11), dtype=np.int64)
        for row in rows:
            matrix[row["true_label"], row[f"{key}_prediction"]] += 1
        fig = confusion_figure(matrix, phase=f"Validation ({key})")
        fig.savefig(output / f"confusion_{key}.png", dpi=130)
        plt.close(fig)
    print(f"Center accuracy: {summary['center_accuracy']:.2%} | Full-frame accuracy: {summary['full_frame_accuracy']:.2%}")
    print(f"Wrong -> right: {summary['wrong_to_right']} | Right -> wrong: {summary['right_to_wrong']}")
    print(f"Diagnostic images: {len(selected)} | Reports: {output}")


if __name__ == "__main__":
    main()
