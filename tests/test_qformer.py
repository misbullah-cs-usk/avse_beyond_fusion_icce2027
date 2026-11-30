import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

from models.qformer import DynamicQFormer, FixedQFormer
from models.qformer_utils import QFormerVisualMixin


class _QFormerHarness(QFormerVisualMixin, nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._init_qformer(input_dim=64, output_dim=64)

    def forward(self, features, target_frames):
        return self._apply_qformer(features, target_frames=target_frames)


class QFormerTest(unittest.TestCase):
    def test_fixed_qformer_reports_fixed_budget(self):
        module = FixedQFormer(input_dim=64, hidden_dim=64, fixed_token_count=4)
        output = module(torch.randn(3, 20, 64))
        self.assertEqual(tuple(output.tokens.shape), (3, 4, 64))
        self.assertTrue(torch.equal(output.token_counts, torch.tensor([4, 4, 4])))

    def test_dynamic_token_cost_reaches_controller(self):
        torch.manual_seed(7)
        module = DynamicQFormer(
            input_dim=64,
            hidden_dim=64,
            max_tokens=12,
            budgets=[1, 2, 4, 8, 12],
            differentiable=True,
            gumbel_temperature=1.0,
        )
        module.train()
        output = module(torch.randn(4, 20, 64))
        (output.token_counts.mean() / 12.0).backward()
        gradient = module.controller.linear.weight.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_dynamic_eval_uses_selected_budget(self):
        module = DynamicQFormer(
            input_dim=64,
            hidden_dim=64,
            max_tokens=12,
            budgets=[1, 2, 4, 8, 12],
            differentiable=True,
        )
        with torch.no_grad():
            module.controller.linear.weight.zero_()
            module.controller.linear.bias.fill_(-10.0)
            module.controller.linear.bias[2] = 10.0
        module.eval()
        features = torch.randn(2, 20, 64)
        first = module(features)
        second = module(features)
        self.assertTrue(torch.equal(first.token_counts, torch.tensor([4.0, 4.0])))
        self.assertTrue(torch.all(first.tokens[:, 4:] == 0))
        self.assertTrue(torch.allclose(first.tokens, second.tokens))

    def test_budget_aware_expansion_does_not_interpolate_zero_padding(self):
        cfg = SimpleNamespace(
            use_qformer=True,
            qformer_type='dynamic',
            qformer_hidden_dim=64,
            qformer_max_tokens=12,
            qformer_budgets=[1, 2, 4, 8, 12],
            qformer_controller_type='trainable',
            qformer_differentiable=True,
            qformer_gumbel_temperature=1.0,
        )
        module = _QFormerHarness(cfg)
        with torch.no_grad():
            module.qformer.controller.linear.weight.zero_()
            module.qformer.controller.linear.bias.fill_(-10.0)
            module.qformer.controller.linear.bias[0] = 10.0
        module.eval()
        expanded = module(torch.randn(2, 20, 64), target_frames=15)
        first_token = module.qformer_out.tokens[:, :1].expand(-1, 15, -1)
        self.assertEqual(tuple(expanded.shape), (2, 15, 64))
        self.assertTrue(torch.allclose(expanded, first_token, atol=1e-6))

    def test_invalid_budget_is_rejected(self):
        module = DynamicQFormer(
            input_dim=64,
            hidden_dim=64,
            max_tokens=4,
            budgets=[1, 8],
            differentiable=True,
        )
        with self.assertRaisesRegex(ValueError, 'budgets'):
            module(torch.randn(1, 10, 64))


if __name__ == '__main__':
    unittest.main()
