"""Optimizer parameter groups for Seg4RRG."""
import torch


def build_optimizer(args, model):
    decoder_parameters = list(model.report_decoder.parameters())
    return getattr(torch.optim, args.optim)(
        [
            {"params": model.segmentor.parameters(), "lr": 1e-4},
            {"params": model.conv1x1.parameters(), "lr": 5e-5},
            {"params": model.visual_extractor.parameters(), "lr": 1e-4},
            {"params": decoder_parameters, "lr": 5e-4},
        ],
        betas=args.adam_betas, eps=args.adam_eps,
        weight_decay=args.weight_decay, amsgrad=args.amsgrad,
    )
