import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from script import analyze, sweep_inference


class DirectionModel(nn.Module):
    def forward(self, images):
        left = images[:, 0, 0, 0]
        return torch.stack((left, torch.zeros_like(left)), dim=1)


class InferenceSweepTest(unittest.TestCase):
    def test_tta_averages_probabilities_and_flips_width(self):
        model = DirectionModel().eval()
        images = torch.tensor([[[[4., -1.]]]])
        expected = (model(images).softmax(1) + model(images.flip(-1)).softmax(1)) / 2
        actual = analyze.prediction_log_probs(model, images, True).exp()
        torch.testing.assert_close(actual, expected)
        self.assertFalse(torch.allclose(actual, ((model(images)+model(images.flip(-1)))/2).softmax(1)))
        torch.testing.assert_close(analyze.prediction_log_probs(model, images), model(images).log_softmax(1))

    def test_all_six_validation_only_and_baseline_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'best_model.pth'
            checkpoint.write_bytes(b'unchanged')
            calls = []

            def evaluate(split, argv):
                self.assertEqual(split, 'validation')
                resize = int(argv[argv.index('--resize-size')+1])
                tta = '--hflip-tta' in argv
                calls.append((resize, tta))
                accuracy = .85 if resize == 240 else .82
                return dict(metrics=dict(samples=3430, accuracy=accuracy, loss=.6, macro_f1=.83),
                            report_dir=f'fake_{resize}_{tta}')

            with patch.object(sweep_inference, 'PROJECT_ROOT', root), \
                 patch.object(sys, 'argv', ['sweep_inference.py', '--checkpoint', str(checkpoint)]), \
                 patch.object(sweep_inference.analyze, 'main', side_effect=evaluate), \
                 contextlib.redirect_stdout(io.StringIO()):
                sweep_inference.main()
            self.assertEqual(calls, [(s, t) for s in (232, 240, 256) for t in (False, True)])
            result = json.loads(next((root/'reports').glob('*/summary.json')).read_text(encoding='utf-8'))
            self.assertEqual(result['baseline']['resize_size'], 256)
            self.assertFalse(result['baseline']['hflip_tta'])
            self.assertEqual(result['selected']['resize_size'], 240)
            self.assertFalse(result['selected']['hflip_tta'])
            self.assertEqual(checkpoint.read_bytes(), b'unchanged')


if __name__ == '__main__':
    unittest.main()
