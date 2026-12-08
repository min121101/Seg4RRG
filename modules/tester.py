import json
from pathlib import Path

import torch

from .dataloaders import R2DataLoader, to_device
from .settings import dataset_paths
from .tokenizers import ReportTokenizer
from models.models import build_seg4rrg
from .metrics import MeanDice, report_scores, read_reports, write_scores


class Tester:
    def __init__(self, model, tokenizer, loader, args):
        self.model, self.tokenizer, self.loader, self.args = model, tokenizer, loader, args

    @torch.no_grad()
    def test(self):
        model, tokenizer, args = self.model, self.tokenizer, self.args
        model.to(args.device).eval()
        dice = MeanDice() if args.segmentation_scores else None
        loader = self.loader
        destination = Path(args.output)
        destinations = [destination] + ([Path(args.segmentation_scores)] if args.segmentation_scores else [])
        if args.scores:
            destinations.append(Path(args.scores))
        if len(set(p.resolve() for p in destinations + [Path(args.checkpoint)])) != len(destinations) + 1:
            raise ValueError("Use different paths for checkpoint, generated reports and segmentation scores")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as stream:
            for batch in loader:
                batch = to_device(batch, args.device)
                result = model(batch["images"], symptom_feature=batch["symptom_features"], mode="sample")
                if dice is not None:
                    dice.update(result[2], batch["reference_masks"])
                metric_refs = tokenizer.decode_batch(batch["report_ids"][:, 1:].tolist())
                for study, reference, metric_ref, ids in zip(batch["study_id"], batch["reference_report"], metric_refs, result[0].tolist()):
                    record = dict(study_id=study, prediction=tokenizer.decode(ids), reference=reference, reference_decoded=metric_ref)
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")


        if dice is not None:
            write_scores(args.segmentation_scores, dice.result())

        if args.scores:
            write_scores(args.scores, report_scores(read_reports(args.output)))

    @torch.no_grad()
    def plot(self):
        from PIL import Image
        import numpy as np
        from torch.nn import functional as F

        folder = Path(self.args.save_dir) / "attentions"
        folder.mkdir(parents=True, exist_ok=True)
        self.model.eval()
        count = 0
        with (folder / "reports.jsonl").open("w", encoding="utf8") as index:
            for batch in self.loader:
                batch = to_device(batch, self.args.device)
                ids, _, _ = self.model(batch["images"], symptom_feature=batch["symptom_features"], mode="sample")
                # Last greedy call recomputes every prefix position with the causal mask.
                attention = self.model.report_decoder.visual_decoder.layers[-1].src_attn.attn.mean(dim=1)
                for sample, study in enumerate(batch["study_id"]):
                    views = batch["images"][sample]
                    if views.ndim == 3:
                        views = views.unsqueeze(0)
                    height, width = views.shape[-2:]
                    gh, gw = (height + 31) // 32, (width + 31) // 32
                    tokens = ids[sample].tolist()
                    length = tokens.index(0) if 0 in tokens else len(tokens)
                    prefix = f"study_{count:05d}"
                    # Include the boundary token when the model predicts an empty report.
                    for pos in range(max(1, length)):
                        maps = attention[sample, pos].reshape(len(views), 1, gh, gw)
                        maps = F.interpolate(maps, (height, width), mode="bilinear", align_corners=False)
                        images = views * views.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
                        images = images + views.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
                        maps = (maps - maps.min()) / (maps.max() - maps.min()).clamp_min(1e-8)
                        red = torch.zeros_like(images)
                        red[:, 0] = 1
                        mixed = (images * (1 - maps * 0.65) + red * maps * 0.65).clamp(0, 1)
                        strip = torch.cat(list(mixed), dim=2).permute(1, 2, 0).cpu().numpy()
                        Image.fromarray((strip * 255).astype(np.uint8)).save(folder / f"{prefix}_{pos:03d}.png")
                    index.write(json.dumps(dict(study_id=study, prefix=prefix, prediction=self.tokenizer.decode(tokens))) + "\n")
                    count += 1
                    if count >= self.args.limit:
                        return


def load_for_inference(args, require_masks=False):
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = checkpoint["config"]
    if args.dataset_name and args.dataset_name != config["dataset_name"]:
        raise ValueError("Checkpoint dataset differs from --dataset_name")
    if config["dataset_name"] == "mimic_cxr" and checkpoint.get("segmentation_routes") != 2:
        raise ValueError("Expected a MIMIC-CXR checkpoint trained with segmentation supervision")
    for key, value in config.items():
        setattr(args, key, value)
    dataset_paths(args)
    tokenizer = ReportTokenizer(args)
    if tokenizer.token2idx != checkpoint["vocabulary"]:
        raise ValueError("Annotation vocabulary differs from checkpoint")
    model = build_seg4rrg(tokenizer.get_vocab_size() + 1, args.dataset_name, args.small, args.max_length)
    model.load_state_dict(checkpoint["model"])
    loader = R2DataLoader(args, tokenizer, args.split, require_masks=require_masks)
    return Tester(model.to(args.device), tokenizer, loader, args)
