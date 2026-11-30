import unittest
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from config import Config
from train import _combine_core_losses, compute_uw_so_loss_dict


class ReviewerLossControlsTest(unittest.TestCase):
    def setUp(self):
        self.losses = {
            'sisdr': torch.tensor(-10.0),
            'stft': torch.tensor(2.0),
            'wavlm': torch.tensor(1.0),
        }

    def test_existing_uw_so_defaults_remain_unchanged(self):
        cfg = Config()
        cfg.use_uw_so_loss = True
        combined, weights = _combine_core_losses(self.losses, cfg, self.losses['sisdr'])
        reference, reference_weights = compute_uw_so_loss_dict(self.losses, temperature=2.0)
        torch.testing.assert_close(combined, reference)
        for name in self.losses:
            torch.testing.assert_close(weights[name], reference_weights[name])

    def test_scale_matched_fixed_weights_sum_to_one(self):
        cfg = Config()
        cfg.use_wavlm_loss = True
        cfg.sisdr_loss_weight = 1 / 3
        cfg.stft_loss_weight = 1 / 3
        cfg.wavlm_loss_weight = 1 / 3
        combined, weights = _combine_core_losses(self.losses, cfg, self.losses['sisdr'])
        torch.testing.assert_close(sum(weights.values()), torch.tensor(1.0))
        torch.testing.assert_close(combined, sum(self.losses.values()) / 3)

    def test_temperature_and_offset_change_weights(self):
        cfg = Config()
        cfg.use_uw_so_loss = True
        _, baseline = _combine_core_losses(self.losses, cfg, self.losses['sisdr'])
        cfg.uw_so_temperature = 1.0
        _, colder = _combine_core_losses(self.losses, cfg, self.losses['sisdr'])
        self.assertNotEqual(float(baseline['stft']), float(colder['stft']))
        cfg.uw_so_temperature = 2.0
        cfg.uw_so_sisdr_offset = 0.0
        _, no_offset = _combine_core_losses(self.losses, cfg, self.losses['sisdr'])
        self.assertNotEqual(float(baseline['sisdr']), float(no_offset['sisdr']))


if __name__ == '__main__':
    unittest.main()
