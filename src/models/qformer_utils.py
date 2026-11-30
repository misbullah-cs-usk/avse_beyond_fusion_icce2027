import torch
import torch.nn.functional as F

from models.qformer import build_qformer


class QFormerVisualMixin:
    def _init_qformer(self, input_dim=64, output_dim=64):
        self.qformer = build_qformer(self.cfg, input_dim)
        self.qformer_out = None
        self.qformer_proj = None
        if self.qformer is not None and self.cfg.qformer_hidden_dim != output_dim:
            import torch.nn as nn

            self.qformer_proj = nn.Linear(self.cfg.qformer_hidden_dim, output_dim)

    def _apply_qformer(self, sequence, target_frames=None):
        self.qformer_out = None
        if self.qformer is None:
            return sequence
        lengths = torch.full(
            (sequence.size(0),),
            sequence.size(1),
            dtype=torch.long,
            device=sequence.device,
        )
        output = self.qformer(sequence, lengths)
        self.qformer_out = output
        tokens = output.tokens
        if self.qformer_proj is not None:
            tokens = self.qformer_proj(tokens)
        if target_frames is not None:
            if output.budget_weights is not None and output.candidate_budgets is not None:
                if self.training:
                    candidates = []
                    for budget in output.candidate_budgets.tolist():
                        candidate = F.interpolate(
                            tokens[:, :int(budget)].transpose(1, 2),
                            size=target_frames,
                            mode='linear',
                            align_corners=False,
                        ).transpose(1, 2)
                        candidates.append(candidate)
                    stacked = torch.stack(candidates, dim=1)
                    weights = output.budget_weights.to(stacked.dtype).unsqueeze(-1).unsqueeze(-1)
                    tokens = torch.sum(stacked * weights, dim=1)
                else:
                    selected_indices = output.budget_weights.argmax(dim=-1)
                    expanded = tokens.new_zeros(tokens.size(0), target_frames, tokens.size(-1))
                    for budget_index in torch.unique(selected_indices).tolist():
                        sample_indices = torch.nonzero(
                            selected_indices == budget_index, as_tuple=False
                        ).squeeze(1)
                        budget = int(output.candidate_budgets[budget_index].item())
                        selected_tokens = tokens.index_select(0, sample_indices)[:, :budget]
                        selected_tokens = F.interpolate(
                            selected_tokens.transpose(1, 2),
                            size=target_frames,
                            mode='linear',
                            align_corners=False,
                        ).transpose(1, 2)
                        expanded[sample_indices] = selected_tokens
                    tokens = expanded
            else:
                tokens = F.interpolate(
                    tokens.transpose(1, 2),
                    size=target_frames,
                    mode='linear',
                    align_corners=False,
                ).transpose(1, 2)
        return tokens
