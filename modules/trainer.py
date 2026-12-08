import json
import os
import tempfile
from pathlib import Path

import torch

from .dataloaders import to_device
from .loss import compute_objective, train_step


def save_checkpoint(path, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp_path = Path(stream.name)
    try:
        torch.save(checkpoint, temp_path)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


class Trainer:
    def __init__(self, model, optimizer, imbalance, train_loader, val_loader, tokenizer, args):
        self.model = model
        self.optimizer = optimizer
        self.imbalance = imbalance
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tokenizer = tokenizer
        self.args = args

    def train(self):
        model, optimizer, imbalance = self.model, self.optimizer, self.imbalance
        train_loader, val_loader = self.train_loader, self.val_loader
        tokenizer, args = self.tokenizer, self.args
        best = float("inf")
        for epoch in range(1, args.epochs + 1):
            training_total = 0.0
            for batch in train_loader:
                batch = to_device(batch, args.device)
                loss = train_step(model, batch, optimizer, imbalance)
                training_total += loss.item() * len(batch["study_id"])
            model.eval()
            imbalance.eval()
            validation_total = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    batch = to_device(batch, args.device)
                    loss, _ = compute_objective(model, batch, imbalance)
                    validation_total += loss.item() * len(batch["study_id"])
            validation = validation_total / len(val_loader.dataset)
            print(json.dumps(dict(epoch=epoch, train_loss=training_total / len(train_loader.dataset),
                                  val_loss=validation, penalties=imbalance.penalties.tolist())))
            if validation < best:
                best = validation
                settings = {key: getattr(args, key) for key in
                            ("dataset_name", "small", "max_length", "threshold", "image_size", "momentum")}
                save_checkpoint(Path(args.checkpoint), dict(model=model.state_dict(), config=settings, segmentation_routes=2,
                                vocabulary=tokenizer.token2idx, imbalance=imbalance.state_dict(), epoch=epoch))
