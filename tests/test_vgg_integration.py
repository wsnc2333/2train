"""小模型验证 VGG 训练、恢复、评估导出流程；真实 VGG 结构另做算子检查。"""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import Dataset
from script import analyze, train_VGG16
from script.model_VGG16 import build_vgg16


class TinyVGG(nn.Module):
    def __init__(self, num_classes=11, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Dropout(dropout),
                                        nn.Linear(4, 4), nn.ReLU(), nn.Dropout(dropout), nn.Linear(4, num_classes))

    def forward(self, images):
        return self.classifier(self.features(images).flatten(1))


class TinyDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.labels = [0, 1, 2, 3]
        self.image_paths = [str(Path(root_dir) / f"{label}_0.jpg") for label in self.labels]

    def __len__(self):
        return 4

    def __getitem__(self, index):
        return torch.full((3, 8, 8), index / 4), self.labels[index]


class VGGIntegrationTest(unittest.TestCase):
    def test_training_resume_and_submission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fake = types.ModuleType("script.construct")
            fake.train_dataset = TinyDataset(root / "training")
            fake.val_dataset = TinyDataset(root / "validation")
            fake.train_transform, fake.val_transform = "train", "val"
            fake.FoodImageDataset = TinyDataset
            fake.data_root = root
            fake.normalization = None
            def train(arguments):
                with patch.dict(sys.modules, {"script.construct": fake}), \
                     patch.object(train_VGG16, "PROJECT_ROOT", root), \
                     patch.object(train_VGG16, "build_vgg16", TinyVGG), \
                     patch.object(sys, "argv", ["train_VGG16.py", "--device", "cpu"] + arguments), \
                     contextlib.redirect_stdout(io.StringIO()):
                    train_VGG16.main()
            train(["--epochs", "1", "--batch-size", "2"])
            run = next((root / "checkpoints").iterdir())
            last = run / "last_checkpoint.pth"
            first = torch.load(last, weights_only=True)
            self.assertEqual(first["config"]["model"], "vgg16")
            self.assertFalse(first["config"]["pretrained"])
            self.assertTrue(first["optimizer_state_dict"]["state"])
            train(["--resume", str(last), "--epochs", "2"])
            resumed = torch.load(last, weights_only=True)
            self.assertEqual(resumed["epoch"], 2)
            self.assertEqual(resumed["scheduler_state_dict"]["last_epoch"], 2)
            self.assertFalse(torch.equal(first["model_state_dict"]["classifier.6.bias"],
                                         resumed["model_state_dict"]["classifier.6.bias"]))
            self.assertEqual(len(list((root / "checkpoints").iterdir())), 1)
            with patch.dict(sys.modules, {"script.construct": fake}), \
                 patch.object(analyze, "PROJECT_ROOT", root), \
                 patch("script.model_VGG16.build_vgg16", TinyVGG), \
                 patch.object(analyze, "mistakes_figure", return_value=None), \
                 patch.object(sys, "argv", ["test.py", "--model", "vgg16", "--device", "cpu",
                                            "--checkpoint", str(run / "best_model.pth")]), \
                 contextlib.redirect_stdout(io.StringIO()):
                analyze.main(split="evaluation")
            with (root / "ans_vgg.csv").open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, ["Id", "Category"])
                rows = list(reader)
            self.assertEqual([row["Id"] for row in rows], [f"{i}_0.jpg" for i in range(4)])
            self.assertTrue(all(0 <= int(row["Category"]) < 11 for row in rows))
            report = next((root / "reports").iterdir())
            metrics = json.loads((report / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual((metrics["model"], metrics["split"], metrics["samples"]), ("vgg16", "evaluation", 4))
            self.assertEqual((root / "ans_vgg.csv").read_bytes(), (report / "ans_vgg.csv").read_bytes())

    def test_model_selection_and_forbidden_flags(self):
        vgg = {"features.0.weight": None, "classifier.6.weight": None}
        resnet = {"backbone.conv1.weight": None, "backbone.fc.1.weight": None}
        self.assertEqual(analyze.select_model(vgg, {}), "vgg16")
        self.assertEqual(analyze.select_model(resnet, {}), "resnet18")
        with self.assertRaises(ValueError):
            analyze.select_model(vgg, {}, "resnet18")
        with self.assertRaises(ValueError):
            build_vgg16(pretrained=True)
        with self.assertRaises(ValueError):
            build_vgg16(freeze_features=True)


if __name__ == "__main__":
    unittest.main()
