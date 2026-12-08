"""Anatomical mask targets, joint training objective, and pixel imbalance loss."""
import torch
from torch import nn
from torch.nn import functional as F


def frontal_reference_masks(bone, lung, heart, mediastinum):
    """Input tensors follow (batch, views, substructures, height, width)."""
    channels = []
    for anatomy in (bone, lung, heart, mediastinum):
        first_view = anatomy[:, 0]
        channels.append((first_view.sum(dim=1, keepdim=True) != 0).to(anatomy.dtype))
    return torch.cat(channels, dim=1)


def joint_training_loss(report_loss, segmentation_loss):
    return 0.6 * report_loss + 0.4 * segmentation_loss


def pixel_imbalance_loss(mask_logits, reference_masks, lambda_fn, lambda_fp):
    """Equation (7) of the revised manuscript. Callers supply the FN/FP coefficients."""
    if mask_logits.shape != reference_masks.shape or mask_logits.ndim != 4 or mask_logits.size(1) != 4:
        raise ValueError("Expected matching (batch, 4, height, width) tensors")
    if lambda_fn < 0 or lambda_fp < 0:
        raise ValueError("Penalty weights must be nonnegative")
    foreground = mask_logits.float().sigmoid()
    target = reference_masks.to(foreground)
    axes = (0, 2, 3)
    true_positive = (foreground * target).sum(axes)
    false_negative = ((1 - foreground) * target).sum(axes)
    false_positive = (foreground * (1 - target)).sum(axes)
    denominator = true_positive + lambda_fn * false_negative + lambda_fp * false_positive
    channel_loss = 1 - (true_positive + 0.1) / (denominator + 0.1)
    return (channel_loss * (target.sum(axes) > 0)).mean()


class DynamicPixelImbalanceLoss(nn.Module):
    """Use the previous batches' relative soft FN/FP counts; preserve state in checkpoints."""
    def __init__(self, momentum=0.9, minimum_weight=0.05):
        super().__init__()
        if not 0 <= momentum < 1 or not 0 <= minimum_weight < 0.5:
            raise ValueError("Invalid dynamic weight settings")
        self.momentum = momentum
        self.minimum_weight = minimum_weight
        self.register_buffer("penalties", torch.tensor([0.5, 0.5]))

    def forward(self, mask_logits, reference_masks):
        lambda_fn, lambda_fp = self.penalties.detach().clone().unbind()
        return pixel_imbalance_loss(mask_logits, reference_masks, lambda_fn, lambda_fp)

    @torch.no_grad()
    def update_after_step(self, mask_logits, reference_masks):
        """Adjust the next step only, using channels eligible in Eq. (7)."""
        if not self.training:
            return
        prediction = mask_logits.detach().float().sigmoid()
        target = reference_masks.float()
        eligible = target.sum((0, 2, 3)).gt(0).view(1, -1, 1, 1)
        missed = ((1 - prediction) * target * eligible).sum()
        extra = (prediction * (1 - target) * eligible).sum()
        total = missed + extra
        if total > 0:
            fn_share = (missed / total).clamp(self.minimum_weight, 1 - self.minimum_weight)
            proposed = torch.stack((fn_share, 1 - fn_share))
            self.penalties.lerp_(proposed, 1 - self.momentum)


def compute_objective(model, batch, imbalance):
    report_ids = batch["report_ids"]
    log_probs, mask_logits = model(batch["images"], targets=report_ids, symptom_feature=batch["symptom_features"])
    # R2GenCMN uses index 0 for BOS, EOS and padding; lengths retain the true EOS.
    positions = torch.arange(report_ids.size(1) - 1, device=report_ids.device)
    valid = positions.unsqueeze(0) < (batch["report_lengths"] - 1).unsqueeze(1)
    report_loss = F.nll_loss(log_probs[valid], report_ids[:, 1:][valid])
    reference = batch["reference_masks"]
    bce = F.binary_cross_entropy_with_logits(mask_logits, reference)
    segmentation_loss = 0.5 * (bce + imbalance(mask_logits, reference))
    return joint_training_loss(report_loss, segmentation_loss), mask_logits


def train_step(model, batch, optimizer, imbalance):
    model.train()
    imbalance.train()
    optimizer.zero_grad(set_to_none=True)
    loss, mask_logits = compute_objective(model, batch, imbalance)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite Seg4RRG objective")
    loss.backward()
    optimizer.step()
    imbalance.update_after_step(mask_logits, batch["reference_masks"])
    return loss.detach()
