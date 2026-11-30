from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class QFormerOutput:
    """Compressed sequence tokens and token-budget diagnostics."""

    tokens: torch.Tensor
    token_mask: torch.Tensor
    token_counts: torch.Tensor
    allocation_logits: torch.Tensor | None = None
    budget_weights: torch.Tensor | None = None
    candidate_budgets: torch.Tensor | None = None
    auxiliary_losses: dict[str, torch.Tensor] = field(default_factory=dict)


class BaseQFormer(nn.Module):
    def forward(self, features, lengths=None):
        raise NotImplementedError


class FixedQFormer(BaseQFormer):
    """Small fixed-token Q-Former-style bottleneck for temporal features."""

    def __init__(self, input_dim, hidden_dim=64, fixed_token_count=4):
        super().__init__()
        self.fixed_token_count = fixed_token_count
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.query = nn.Parameter(torch.randn(fixed_token_count, hidden_dim) * 0.02)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, features, lengths=None):
        if features.ndim != 3:
            raise ValueError(f'Q-Former features must be [B, T, D], got {tuple(features.shape)}')
        batch = features.size(0)
        memory = self.proj(features)
        query = self.query.unsqueeze(0).expand(batch, -1, -1)
        tokens, _ = self.attn(query, memory, memory)
        tokens = self.norm(tokens + query)
        mask = torch.ones(batch, self.fixed_token_count, dtype=torch.bool, device=features.device)
        counts = torch.full((batch,), self.fixed_token_count, dtype=torch.long, device=features.device)
        return QFormerOutput(tokens=tokens, token_mask=mask, token_counts=counts)


@dataclass
class TokenAllocationDecision:
    selected_budget: torch.Tensor
    budget_logits: torch.Tensor
    normalized_cost: torch.Tensor
    confidence: torch.Tensor


class DummyTokenController(nn.Module):
    """Deterministic controller selecting the median configured budget."""

    def __init__(self, budgets):
        super().__init__()
        self.register_buffer('budgets_tensor', torch.tensor(budgets, dtype=torch.long))

    def forward(self, features):
        batch = features.size(0)
        budgets = self.budgets_tensor
        index = int(budgets.numel() // 2)
        logits = features.new_zeros(batch, budgets.numel())
        logits[:, index] = 1.0
        selected = budgets[index].expand(batch).to(features.device)
        return TokenAllocationDecision(
            selected_budget=selected,
            budget_logits=logits,
            normalized_cost=selected.float() / budgets.max().float().clamp_min(1.0),
            confidence=torch.ones(batch, device=features.device),
        )


class TrainableTokenController(nn.Module):
    """Simple trainable token-budget classifier."""

    def __init__(self, input_dim, budgets):
        super().__init__()
        self.register_buffer('budgets_tensor', torch.tensor(budgets, dtype=torch.long))
        self.linear = nn.Linear(input_dim, len(budgets))

    def forward(self, features):
        pooled = features.mean(dim=1)
        logits = self.linear(pooled)
        indices = logits.argmax(dim=-1)
        budgets = self.budgets_tensor.to(features.device)
        selected = budgets[indices]
        return TokenAllocationDecision(
            selected_budget=selected,
            budget_logits=logits,
            normalized_cost=selected.float() / budgets.max().float().clamp_min(1.0),
            confidence=torch.softmax(logits, dim=-1).amax(dim=-1),
        )


class DynamicQFormer(BaseQFormer):
    """Q-Former-style bottleneck with a per-sample token budget."""

    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        max_tokens=12,
        budgets=None,
        controller_type='trainable',
        differentiable=False,
        gumbel_temperature=1.0,
    ):
        super().__init__()
        budgets = budgets or [1, 2, 4, 8, 12]
        self.max_tokens = max_tokens
        self.differentiable = differentiable
        self.gumbel_temperature = gumbel_temperature
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.query = nn.Parameter(torch.randn(max_tokens, hidden_dim) * 0.02)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        if controller_type == 'dummy':
            self.controller = DummyTokenController(budgets)
        else:
            self.controller = TrainableTokenController(input_dim, budgets)

    def _attend(self, memory, token_count):
        query = self.query[:token_count].unsqueeze(0).expand(memory.size(0), -1, -1)
        tokens, _ = self.attn(query, memory, memory)
        return self.norm(tokens + query)

    def forward(self, features, lengths=None):
        if features.ndim != 3:
            raise ValueError(f'Q-Former features must be [B, T, D], got {tuple(features.shape)}')
        decision = self.controller(features)
        batch = features.size(0)
        memory = self.proj(features)
        arange = torch.arange(self.max_tokens, device=features.device)
        budgets = self.controller.budgets_tensor.to(features.device)
        if torch.any(budgets < 1) or torch.any(budgets > self.max_tokens):
            raise ValueError(
                f'Q-Former budgets must be within [1, {self.max_tokens}], got {budgets.tolist()}'
            )

        if self.differentiable and isinstance(self.controller, TrainableTokenController):
            if self.training:
                budget_weights = torch.nn.functional.gumbel_softmax(
                    decision.budget_logits,
                    tau=self.gumbel_temperature,
                    hard=True,
                    dim=-1,
                )
            else:
                indices = decision.budget_logits.argmax(dim=-1)
                budget_weights = torch.nn.functional.one_hot(
                    indices,
                    num_classes=decision.budget_logits.size(-1),
                ).to(memory.dtype)
        else:
            indices = decision.budget_logits.argmax(dim=-1)
            budget_weights = torch.nn.functional.one_hot(
                indices,
                num_classes=decision.budget_logits.size(-1),
            ).to(memory.dtype)

        selected_budgets = budgets[budget_weights.argmax(dim=-1)]
        if self.training:
            tokens = self._attend(memory, self.max_tokens)
        else:
            # At inference, compute only the query tokens selected for each sample.
            tokens = memory.new_zeros(batch, self.max_tokens, self.query.size(-1))
            for budget in torch.unique(selected_budgets).tolist():
                indices = torch.nonzero(selected_budgets == budget, as_tuple=False).squeeze(1)
                group_tokens = self._attend(memory.index_select(0, indices), int(budget))
                tokens[indices, :int(budget)] = group_tokens

        budgets_float = budgets.to(memory.dtype)
        candidate_masks = arange.unsqueeze(0) < budgets.unsqueeze(1)
        mask = budget_weights @ candidate_masks.to(memory.dtype)
        token_counts = budget_weights @ budgets_float
        tokens = tokens * mask.unsqueeze(-1)
        return QFormerOutput(
            tokens=tokens,
            token_mask=mask,
            token_counts=token_counts,
            allocation_logits=decision.budget_logits,
            budget_weights=budget_weights,
            candidate_budgets=budgets,
            auxiliary_losses={'normalized_token_cost': decision.normalized_cost.mean()},
        )


def build_qformer(cfg, input_dim):
    if not getattr(cfg, 'use_qformer', False) or getattr(cfg, 'qformer_type', 'none') == 'none':
        return None
    if cfg.qformer_type == 'fixed':
        return FixedQFormer(
            input_dim=input_dim,
            hidden_dim=cfg.qformer_hidden_dim,
            fixed_token_count=cfg.qformer_fixed_token_count,
        )
    if cfg.qformer_type == 'dynamic':
        return DynamicQFormer(
            input_dim=input_dim,
            hidden_dim=cfg.qformer_hidden_dim,
            max_tokens=cfg.qformer_max_tokens,
            budgets=cfg.qformer_budgets,
            controller_type=cfg.qformer_controller_type,
            differentiable=getattr(cfg, 'qformer_differentiable', False),
            gumbel_temperature=getattr(cfg, 'qformer_gumbel_temperature', 1.0),
        )
    raise ValueError(f'Unknown qformer_type: {cfg.qformer_type}')
