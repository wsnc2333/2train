"""VGG16 独立训练入口；复用数据预处理、训练统计和安全保存函数。"""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

if __package__:
    from .model_VGG16 import build_vgg16
    from .train import run_epoch, save_checkpoint
else:
    from model_VGG16 import build_vgg16
    from train import run_epoch, save_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Food-11 VGG16：无预训练，全部参数训练")
    parser.add_argument("--epochs", type=int, help="总轮数，新训练默认 30；续训默认沿用原目标")
    parser.add_argument("--batch-size", type=int, help="新训练默认 8；VGG16 显存占用较大")
    parser.add_argument("--lr", type=float, help="新训练默认 0.01；SGD 的学习率")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume", type=Path, help="VGG16 的 last_checkpoint.pth")
    parser.add_argument("--smoke-test", action="store_true", help="每类两张图片，一轮检查流程")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("epochs 必须大于 0")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("batch-size 必须大于 0")
    if args.lr is not None and not 0 < args.lr < float("inf"):
        parser.error("lr 必须是有限正数")
    if args.num_workers < 0 or (args.smoke_test and args.resume):
        parser.error("num-workers 不能为负，smoke-test 不能与 resume 同用")
    if args.resume and (args.lr is not None or args.batch_size is not None):
        parser.error("续训沿用断点中的学习率和批次大小，请不要同时指定 --lr / --batch-size")
    if __package__:
        from .construct import train_dataset, val_dataset, train_transform, val_transform
    else:
        from construct import train_dataset, val_dataset, train_transform, val_transform
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用")
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if "optimizer_state_dict" not in checkpoint or checkpoint.get("config", {}).get("model") != "vgg16":
            parser.error("请使用 VGG16 的完整 last_checkpoint.pth，不能使用 ResNet 或单独权重文件")
        config = dict(checkpoint["config"])
        if config["smoke_test"]:
            parser.error("短测检查点不能用于正式续训")
        for key, current in (("train_transform", train_transform), ("val_transform", val_transform)):
            if config[key] != repr(current):
                parser.error(f"{key} 与断点不同，请恢复原预处理")
    else:
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
        config = {
            "model": "vgg16", "run_name": f"{'smoke_vgg16' if args.smoke_test else 'vgg16'}_{stamp}",
            "num_classes": 11, "pretrained": False, "freeze_features": False,
            "dropout": 0.5, "seed": 42, "smoke_test": args.smoke_test,
            # 标准 VGG16 分类器较大，默认用小批次和 SGD 控制显存占用。
            "batch_size": args.batch_size or (2 if args.smoke_test else 8),
            "optimizer": "SGD", "lr": args.lr if args.lr is not None else 0.01,
            "momentum": 0.9, "weight_decay": 0.0005,
            "scheduler": "StepLR", "step_size": 10, "gamma": 0.1,
            "train_transform": repr(train_transform), "val_transform": repr(val_transform),
            "torch_version": str(torch.__version__),
        }
    config["epochs"] = 1 if args.smoke_test else (args.epochs if args.epochs is not None else config.get("epochs", 30))
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    if args.smoke_test:
        def small(dataset):
            indices = []
            for label in range(11):
                indices.extend([i for i, y in enumerate(dataset.labels) if y == label][:2])
            return Subset(dataset, indices)
        train_dataset, val_dataset = small(train_dataset), small(val_dataset)
    loaders = [DataLoader(dataset, batch_size=config["batch_size"], shuffle=shuffle,
                          num_workers=args.num_workers, pin_memory=device.type == "cuda")
               for dataset, shuffle in ((train_dataset, True), (val_dataset, False))]
    config.update({"train_samples": len(train_dataset), "val_samples": len(val_dataset),
                   "device": str(device), "num_workers": args.num_workers})
    model = build_vgg16(num_classes=11, dropout=config["dropout"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=config["lr"], momentum=config["momentum"],
                                weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["step_size"], gamma=config["gamma"])
    start_epoch, best_acc = 0, -1.0
    if checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch, best_acc = checkpoint["epoch"], checkpoint["best_acc"]
        torch.set_rng_state(checkpoint["torch_rng_state"])
        random.setstate(checkpoint["python_rng_state"])
        if device.type == "cuda" and len(checkpoint["cuda_rng_states"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        if start_epoch >= config["epochs"]:
            parser.error(f"已训练 {start_epoch} 轮，请设置更大的 --epochs")
        del checkpoint  # VGG 断点较大，恢复后释放额外的 CPU 内存。
    output = PROJECT_ROOT / "checkpoints" / config["run_name"]
    logs = PROJECT_ROOT / "runs" / config["run_name"]
    output.mkdir(parents=True, exist_ok=bool(args.resume))
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "model_structure.txt").write_text(str(model), encoding="utf-8")
    print(f"Device: {device}\nCheckpoints: {output}\nLogs: {logs}", flush=True)
    with SummaryWriter(str(logs), purge_step=start_epoch + 1 if args.resume else None) as writer:
        writer.add_text("Model/structure", f"```text\n{model}\n```", start_epoch)
        writer.add_text("Experiment/config", json.dumps(config, ensure_ascii=False, indent=2), start_epoch)
        for epoch in range(start_epoch, config["epochs"]):
            started = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            training = run_epoch(model, loaders[0], criterion, device, optimizer)
            validation = run_epoch(model, loaders[1], criterion, device)
            step = epoch + 1
            elapsed = time.perf_counter() - started
            for phase, metrics in (("train", training), ("validation", validation)):
                writer.add_scalar(f"Loss/{phase}", metrics["loss"], step)
                writer.add_scalar(f"Accuracy/{phase}", metrics["accuracy"], step)
            writer.add_scalar("LearningRate", lr, step)
            writer.add_scalar("Time/epoch_seconds", elapsed, step)
            writer.flush()
            print(f"Epoch [{step}/{config['epochs']}] Train Loss: {training['loss']:.4f} Acc: {training['accuracy']:.2%} | "
                  f"Val Loss: {validation['loss']:.4f} Acc: {validation['accuracy']:.2%} | LR: {lr:.6g} | {elapsed:.1f}s", flush=True)
            if validation["accuracy"] > best_acc:
                best_acc = validation["accuracy"]
                save_checkpoint(model.state_dict(), output / "best_model.pth")
            scheduler.step()
            save_checkpoint({"epoch": step, "best_acc": best_acc, "config": config,
                             "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                             "scheduler_state_dict": scheduler.state_dict(),
                             "train_metrics": training, "val_metrics": validation,
                             "torch_rng_state": torch.get_rng_state(), "python_rng_state": random.getstate(),
                             "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else []},
                            output / "last_checkpoint.pth")
    print(f"Best validation accuracy: {best_acc:.2%}")


if __name__ == "__main__":
    main()
