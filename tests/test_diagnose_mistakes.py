import contextlib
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
from torchvision.io import write_jpeg
from torchvision.transforms import v2
from script import diagnose_mistakes as diagnosis


class TinyModel(nn.Module):
    def __init__(self, num_classes=11, dropout=0.2):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor([3.] + [0.] * (num_classes - 1)))

    def forward(self, images):
        return self.bias.expand(len(images), -1)


class DiagnosisTest(unittest.TestCase):
    def test_full_frame_preserves_edges_and_aspect_ratio(self):
        norm = v2.Normalize([0., 0., 0.], [1., 1., 1.])
        image = torch.zeros(3, 4, 8, dtype=torch.uint8)
        image[0, :, :2] = 255
        image[1, :, -2:] = 255
        result = diagnosis.FullFrameTransform(8, norm)(image)
        self.assertEqual(tuple(result.shape), (3, 8, 8))
        torch.testing.assert_close(result[:, 2:6], image.float() / 255)
        self.assertEqual(result[:, :2].sum().item(), 0.)
        self.assertEqual(result[:, 6:].sum().item(), 0.)

    def test_transition_counts_and_selection(self):
        rows = [dict(filename=str(i), true_label=i % 2, center_correct=a, full_correct=b, transition=t)
                for i, (a, b, t) in enumerate([(False, True, 'wrong_to_right'),
                                               (True, False, 'right_to_wrong'),
                                               (True, True, 'both_right'),
                                               (False, False, 'both_wrong')])]
        stats = diagnosis.summarize(rows)
        self.assertEqual(stats['center_accuracy'], .5)
        self.assertEqual(stats['full_frame_accuracy'], .5)
        self.assertEqual(stats['wrong_to_right'], 1)
        self.assertEqual(stats['right_to_wrong'], 1)
        first = diagnosis.choose_examples(rows, [0, 1], 1, 1, 42)
        self.assertEqual(first, diagnosis.choose_examples(rows, [0, 1], 1, 1, 42))
        self.assertEqual(len(first), 4)

    def test_end_to_end_reports_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_root = root / 'validation'
            image_root.mkdir()
            paths = []
            for label in range(3):
                path = image_root / f'{label}_0.jpg'
                write_jpeg(torch.full((3, 12, 20), 50 + label * 60, dtype=torch.uint8), str(path))
                paths.append(str(path))
            norm = v2.Normalize([.5] * 3, [.25] * 3)
            transform = v2.Compose([v2.Resize(10, antialias=True), v2.CenterCrop((8, 8)),
                                    v2.ToDtype(torch.float32, scale=True), norm])
            fake = types.ModuleType('script.construct')
            fake.data_root, fake.val_transform, fake.normalization = root, transform, norm
            fake.FoodImageDataset = lambda _: types.SimpleNamespace(image_paths=paths, labels=[0, 1, 2])
            # 主流程需要 len(dataset)。
            class DatasetInfo:
                image_paths, labels = paths, [0, 1, 2]

                def __len__(self):
                    return len(self.labels)
            fake.FoodImageDataset = lambda _: DatasetInfo()
            checkpoint = root / 'best_model.pth'
            torch.save(TinyModel().state_dict(), checkpoint)
            (root / 'config.json').write_text(json.dumps({'val_transform': repr(transform)}), encoding='utf-8')
            output = root / 'output'
            args = ['diagnose_mistakes.py', '--checkpoint', str(checkpoint), '--device', 'cpu',
                    '--output-dir', str(output), '--per-class', '1', '--correct-per-class', '1']
            with patch.dict(sys.modules, {'script.construct': fake}), patch.object(sys, 'argv', args), \
                 patch.object(diagnosis, 'select_model', return_value='resnet18'), \
                 patch.object(diagnosis, 'FoodResNet18', TinyModel), contextlib.redirect_stdout(io.StringIO()):
                diagnosis.main()
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    diagnosis.main()
            stats = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(stats['samples'], 3)
            self.assertEqual(stats['both_right'], 1)
            self.assertEqual(stats['both_wrong'], 2)
            for name in ['page_001.png', 'confusion_center.png', 'confusion_full.png',
                         'comparisons.csv', 'manual_review.csv']:
                self.assertTrue((output / name).is_file(), name)


if __name__ == '__main__':
    unittest.main()
