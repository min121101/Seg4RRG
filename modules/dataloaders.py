import torch
from torch.utils.data import DataLoader
from .datasets import RadiographStudies, collate_studies


class R2DataLoader(DataLoader):
    """Load Seg4RRG studies using the R2GenCMN split conventions."""
    def __init__(self, args, tokenizer, split, shuffle=False, require_masks=False):
        studies = RadiographStudies(args, tokenizer, split, require_masks)
        if not len(studies):
            raise ValueError("Empty split: " + split)
        super().__init__(studies, batch_size=args.batch_size, shuffle=shuffle,
                         num_workers=args.workers, collate_fn=collate_studies)


def to_device(batch, device):
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
