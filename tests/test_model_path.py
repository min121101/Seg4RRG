import unittest

import torch
from torch import nn

from models.models import Seg4RRG
from modules.loss import frontal_reference_masks, joint_training_loss, pixel_imbalance_loss


class FixtureSegmentor(nn.Module):
    def forward(self, image):
        self.input_image = image
        local = image[:, :1].repeat(1, 16, 1, 1)
        return local[:, :4], image, local


class FixtureEncoder(nn.Module):
    def forward(self, image):
        return image.flatten(2).transpose(1, 2), image.mean((2, 3))


class FixtureDecoder(nn.Module):
    def forward(self, pooled, patches, targets=None, symptom_feature=None, mode=None, update_opts=None):
        self.inputs = pooled, patches, symptom_feature
        if mode == "sample":
            return patches, pooled
        return patches


class ModelPathTests(unittest.TestCase):
    def test_iu_routes_views_and_preserves_api(self):
        model = Seg4RRG(FixtureSegmentor(), FixtureEncoder(), FixtureDecoder()).eval()
        views = torch.randn(2, 2, 3, 4, 4)
        symptoms = torch.randn(2, 18, 512)
        scores, masks = model(views, symptom_feature=symptoms)
        self.assertTrue(torch.equal(model.segmentor.input_image, views[:, 0]))
        self.assertTrue(torch.equal(scores[:, 16:], views[:, 1].flatten(2).transpose(1, 2)))
        self.assertEqual(masks.shape, (2, 4, 4, 4))
        self.assertIs(model.report_decoder.inputs[2], symptoms)
        sampled, pooled, sampled_masks = model(views, symptom_feature=symptoms, mode="sample")
        self.assertTrue(torch.equal(scores, sampled))
        self.assertTrue(torch.equal(masks, sampled_masks))
        self.assertEqual(pooled.shape, (2, 2, 3))

    def test_mimic_uses_single_image(self):
        model = Seg4RRG(FixtureSegmentor(), FixtureEncoder(), FixtureDecoder(), "mimic_cxr")
        image = torch.randn(2, 3, 4, 4)
        scores, masks = model(image)
        sampled, _, sampled_masks = model(image, mode="sample")
        self.assertTrue(torch.equal(scores, sampled))
        self.assertTrue(torch.equal(masks, sampled_masks))
        self.assertTrue(torch.equal(model.segmentor.input_image, image))

    def test_mask_order_missing_foreground_and_denominator(self):
        bone = torch.zeros(1, 2, 2, 1, 1)
        lung = bone.clone()
        bone[:, 1] = 1
        lung[:, 0, 1] = 1
        masks = frontal_reference_masks(bone, lung, bone, bone)
        self.assertEqual(masks.flatten().tolist(), [0, 1, 0, 0])
        logits = torch.zeros_like(masks, requires_grad=True)
        loss = pixel_imbalance_loss(logits, masks, 0.5, 0.5)
        self.assertAlmostEqual(loss.item(), (1 - 0.6 / 0.85) / 4)
        joint_training_loss(logits.sum(), loss).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main()
