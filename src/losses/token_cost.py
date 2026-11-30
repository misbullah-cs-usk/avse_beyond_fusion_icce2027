def token_cost_penalty(token_counts, max_tokens):
    return token_counts.float().mean() / float(max(max_tokens, 1))
