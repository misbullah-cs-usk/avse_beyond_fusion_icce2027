import torch


def pairwise_ranking_loss(preferred, rejected, margin=1.0):
    """Margin loss where preferred quality should exceed rejected quality."""
    return torch.relu(margin - preferred + rejected).mean()


def logistic_preference_loss(preferred, rejected):
    """Bradley-Terry style preference loss."""
    return torch.nn.functional.softplus(-(preferred - rejected)).mean()
