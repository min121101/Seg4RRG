"""Seg4RRG image encoding, feature fusion, and report decoding."""
import torch
from torch import nn

from modules.report_decoder import ReportConfig, ReportDecoder
from modules.visual_extractor import Segmentor, VisualFeatureExtractor


class Seg4RRG(nn.Module):
    """Accept the original three modules so their checkpoint layout stays intact."""

    def __init__(self, segmentor, visual_encoder, report_decoder, dataset_name="iu_xray"):
        super().__init__()
        if dataset_name not in ("iu_xray", "mimic_cxr"):
            raise ValueError("Expected iu_xray or mimic_cxr")
        self.dataset_name = dataset_name
        # Registered names are also keys in historical PyTorch checkpoints.
        self.UNet = segmentor
        self.visual_extractor = visual_encoder
        self.encoder_decoder = report_decoder
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(19, 3, kernel_size=1), nn.BatchNorm2d(3), nn.ReLU(inplace=True)
        )
        self.shortcut = nn.Sequential()

    @property
    def segmentor(self):
        return self.UNet

    @property
    def report_decoder(self):
        return self.encoder_decoder

    def encode_segmented_view(self, frontal):
        """Fuse anatomical local/global features with the selected radiograph."""
        predicted_masks, global_features, local_features = self.segmentor(frontal)
        frontal_input = self.conv1x1(torch.cat((local_features, frontal), dim=1))
        frontal_patches, frontal_pooled = self.visual_extractor(frontal_input)
        global_tokens = global_features.flatten(2).transpose(1, 2)
        frontal_patches = frontal_patches + self.shortcut(global_tokens)
        return frontal_pooled, frontal_patches, predicted_masks

    def encode_iu_xray(self, radiographs):
        frontal, lateral = radiographs.unbind(dim=1)
        frontal_pooled, frontal_patches, predicted_masks = self.encode_segmented_view(frontal)
        lateral_patches, lateral_pooled = self.visual_extractor(lateral)
        visual_tokens = torch.cat((frontal_patches, lateral_patches), dim=1)
        pooled_views = torch.stack((frontal_pooled, lateral_pooled), dim=1)
        return pooled_views, visual_tokens, predicted_masks

    def forward(self, images, targets=None, symptom_feature=None, mode="train", update_opts=None):
        """Use the experiment's calling convention and dataset-specific return values."""
        if self.dataset_name == "iu_xray":
            pooled_views, visual_tokens, predicted_masks = self.encode_iu_xray(images)
        else:
            pooled_views, visual_tokens, predicted_masks = self.encode_segmented_view(images)

        if mode == "train":
            report_scores = self.report_decoder(
                pooled_views, visual_tokens, targets, symptom_feature=symptom_feature, mode="forward"
            )
            return report_scores, predicted_masks
        if mode == "sample":
            report_ids, token_scores = self.report_decoder(
                pooled_views, visual_tokens, symptom_feature=symptom_feature,
                mode="sample", update_opts={} if update_opts is None else update_opts,
            )
            return report_ids, token_scores, predicted_masks
        raise ValueError("Expected train or sample")

def build_seg4rrg(vocabulary_size, dataset_name="iu_xray", small=False, max_length=60, visual_weights=None):
    """Build the complete model locally. Vocabulary size includes the zero boundary token."""
    if vocabulary_size < 2 or not 1 <= max_length <= 5000:
        raise ValueError("Invalid vocabulary size or maximum report length")
    if small:
        config = ReportConfig(64, 4, 1, 32, 4, max_length, 0.1)
    else:
        config = ReportConfig(max_length=max_length)
    decoder = ReportDecoder(vocabulary_size, 512 if small else 2048, config)
    return Seg4RRG(Segmentor(small), VisualFeatureExtractor(small, visual_weights), decoder, dataset_name)
