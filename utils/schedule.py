import math


def warmup_cosine_lr(step, total_steps, lr_peak, lr_min_ratio=0.0, warmup_steps=2000):
    """Linear warmup followed by cosine decay."""
    if total_steps <= 0:
        return lr_peak

    warmup_steps = min(max(0, warmup_steps), max(0, total_steps - 1))

    if warmup_steps > 0 and step < warmup_steps:
        return lr_peak * float(step + 1) / float(warmup_steps)

    if total_steps <= warmup_steps + 1:
        return lr_peak

    progress = float(step - warmup_steps) / float(total_steps - warmup_steps - 1)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    scale = lr_min_ratio + (1.0 - lr_min_ratio) * cosine
    return lr_peak * scale
