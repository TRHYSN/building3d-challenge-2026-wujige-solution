from __future__ import annotations


def focal_cross_entropy(logits, targets, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
    """Focal cross entropy for binary or two-class edge logits."""
    import torch
    import torch.nn.functional as F

    if logits.shape[-1] == 2:
        ce = F.cross_entropy(logits, targets.long(), reduction="none")
        probs = logits.softmax(dim=-1)
        pt = probs.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
        alpha_t = torch.where(
            targets.long() == 1,
            torch.as_tensor(alpha, device=logits.device),
            torch.as_tensor(1.0 - alpha, device=logits.device),
        )
        loss = alpha_t * ((1.0 - pt) ** gamma) * ce
    else:
        binary_logits = logits.squeeze(-1)
        binary_targets = targets.float()
        ce = F.binary_cross_entropy_with_logits(binary_logits, binary_targets, reduction="none")
        prob = binary_logits.sigmoid()
        pt = prob * binary_targets + (1.0 - prob) * (1.0 - binary_targets)
        alpha_t = alpha * binary_targets + (1.0 - alpha) * (1.0 - binary_targets)
        loss = alpha_t * ((1.0 - pt) ** gamma) * ce

    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"unknown reduction: {reduction}")

