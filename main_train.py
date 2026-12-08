"""Train Seg4RRG with the R2GenCMN experiment layout."""
from models.models import build_seg4rrg
from modules.dataloaders import R2DataLoader
from modules.loss import DynamicPixelImbalanceLoss
from modules.optimizers import build_optimizer
from modules.settings import dataset_paths, experiment_args
from modules.tokenizers import ReportTokenizer
from modules.trainer import Trainer


def main():
    args = experiment_args("train")
    args.dataset_name = args.dataset_name or "iu_xray"
    dataset_paths(args)
    tokenizer = ReportTokenizer(args)
    train_loader = R2DataLoader(args, tokenizer, "train", shuffle=True, require_masks=True)
    val_loader = R2DataLoader(args, tokenizer, "val", require_masks=True)
    model = build_seg4rrg(tokenizer.get_vocab_size() + 1, args.dataset_name,
                          args.small, args.max_length, args.visual_weights).to(args.device)
    optimizer = build_optimizer(args, model)
    imbalance = DynamicPixelImbalanceLoss(args.momentum).to(args.device)
    Trainer(model, optimizer, imbalance, train_loader, val_loader, tokenizer, args).train()


if __name__ == "__main__":
    main()
