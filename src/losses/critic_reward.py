def critic_reward_loss(predicted_quality):
    """Maximize predicted quality by minimizing its negative mean."""
    return -predicted_quality.mean()
