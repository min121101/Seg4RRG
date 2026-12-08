"""Study-level R2GenCMN annotation reader for IU-Xray and MIMIC-CXR."""
import os
import pickle
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from torchvision import transforms


ANATOMY_ORDER = ("bone", "lung", "heart", "mediastinum")


class RadiographStudies(Dataset):
    def __init__(self, args, tokenizer, split, require_masks):
        self.studies = tokenizer.ann[split]
        self.tokenizer = tokenizer
        self.dataset = args.dataset_name
        self.root = Path(args.images)
        self.mask_root = Path(args.masks) if args.masks else None
        self.require_masks = require_masks
        if self.require_masks and self.mask_root is None:
            raise ValueError("Anatomical supervision needs --masks")
        feature_root = Path(__file__).resolve().parents[1] / "data" / "kiut"
        filename = "iu_symptom_pro.h5" if self.dataset == "iu_xray" else "symptom_pro.h5"
        self.probability_file = args.probabilities or feature_root / filename
        self._probabilities = None
        self._reader_pid = None
        self.max_length = args.max_length
        self.size = args.image_size
        self.transform = transforms.Compose([
            transforms.Resize((self.size, self.size)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        with h5py.File(args.embeddings or feature_root / "symptom_f.h5", "r") as file:
            self.embeddings = torch.as_tensor(file["feature_embedding"][()], dtype=torch.float32)
        if self.embeddings.shape != (18, 512):
            raise ValueError("Expected feature_embedding with shape (18,512)")

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_probabilities=None, _reader_pid=None)
        return state

    def probability_reader(self):
        pid = os.getpid()
        if self._reader_pid != pid:
            if self._probabilities is not None:
                self._probabilities.close()
            self._probabilities = h5py.File(self.probability_file, "r")
            self._reader_pid = pid
        return self._probabilities

    def __len__(self):
        return len(self.studies)

    def read_masks(self, study_id, image_path, mask_key):
        key = mask_key or (Path(image_path).stem if self.dataset == "mimic_cxr" else study_id)
        array_file = self.mask_root / (key + ".npy")
        if array_file.exists():
            masks = torch.as_tensor(np.load(array_file, allow_pickle=False))
        elif self.dataset == "mimic_cxr" or mask_key is not None:
            raise FileNotFoundError(f"Missing mask for {image_path}: {array_file}")
        else:
            channels = []
            for anatomy in ANATOMY_ORDER:
                path = self.mask_root / study_id / "0_mask" / (anatomy + "_concat.pkl")
                with path.open("rb") as stream:
                    components = torch.as_tensor(pickle.load(stream))
                if components.ndim < 2:
                    raise ValueError("Expected spatial mask in " + str(path))
                channels.append(components.reshape(-1, *components.shape[-2:]).ne(0).any(0))
            masks = torch.stack(channels)
        if masks.ndim != 3 or masks.size(0) != 4:
            raise ValueError("Expected four anatomical masks for " + study_id)
        return F.interpolate(masks.ne(0).float().unsqueeze(0), (self.size, self.size), mode="nearest")[0]

    def __getitem__(self, index):
        study = self.studies[index]
        study_id = str(study["id"])
        paths = study["image_path"]
        if not paths or (self.dataset == "iu_xray" and len(paths) != 2):
            raise ValueError("Unexpected number of views for " + study_id)
        if self.dataset == "mimic_cxr":
            paths = paths[:1]
        views = []
        for path in paths:
            with Image.open(self.root / path) as image:
                views.append(self.transform(image.convert("RGB")))
        file = self.probability_reader()
        if self.dataset == "mimic_cxr":
            keys = (Path(paths[0]).name, study_id)
        else:
            keys = (study_id, Path(paths[0]).name)
        if study.get("probability_key") is not None:
            keys = (study["probability_key"],)
        key = next((key for key in keys if key is not None and key in file), None)
        if key is None:
            raise KeyError("No finding probabilities for " + study_id)
        probabilities = torch.as_tensor(file[key][()], dtype=torch.float32).flatten()
        if probabilities.shape != (18,) or not torch.isfinite(probabilities).all():
            raise ValueError("Invalid finding probabilities for " + study_id)
        report = study.get("report", "")
        tokens = self.tokenizer(report)[:self.max_length + 1]
        tokens[-1] = 0
        sample = dict(study_id=study_id, reference_report=report,
                      images=torch.stack(views) if len(views) == 2 else views[0],
                      symptom_features=self.embeddings * probabilities[:, None],
                      report_ids=torch.tensor(tokens, dtype=torch.long))
        if self.require_masks:
            sample["reference_masks"] = self.read_masks(study_id, paths[0], study.get("mask_key"))
        return sample


def collate_studies(studies):
    reports = [entry["report_ids"] for entry in studies]
    batch = dict(report_ids=pad_sequence(reports, batch_first=True),
                 report_lengths=torch.tensor([len(report) for report in reports]))
    for key in studies[0]:
        if key == "report_ids":
            continue
        values = [entry[key] for entry in studies]
        batch[key] = torch.stack(values) if isinstance(values[0], torch.Tensor) else values
    return batch
