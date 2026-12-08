import unittest

import torch

from modules.report_decoder import ReportConfig, ReportDecoder
from modules.loss import DynamicPixelImbalanceLoss


class DynamicTrainingTests(unittest.TestCase):
    def test_penalties_follow_errors_and_freeze_in_validation(self):
        criterion = DynamicPixelImbalanceLoss(momentum=0.5)
        masks = torch.ones(1, 4, 2, 2)
        logits = torch.full_like(masks, -5)
        criterion.update_after_step(logits, masks)
        self.assertTrue(criterion.penalties[0] > criterion.penalties[1])
        self.assertAlmostEqual(criterion.penalties.sum().item(), 1.0)
        saved = criterion.penalties.clone()
        criterion.update_after_step(logits, torch.zeros_like(masks))
        self.assertTrue(torch.equal(saved, criterion.penalties))
        criterion.eval()
        criterion.update_after_step(logits, masks)
        self.assertTrue(torch.equal(saved, criterion.penalties))
        restored = DynamicPixelImbalanceLoss()
        restored.load_state_dict(criterion.state_dict())
        self.assertTrue(torch.equal(saved, restored.penalties))

    def test_future_report_words_do_not_leak_through_distillation(self):
        torch.manual_seed(9)
        decoder = ReportDecoder(10, 8, ReportConfig(16, 4, 1, 8, 2, 6, 0.0)).eval()
        visual = torch.randn(1, 3, 8)
        findings = torch.randn(1, 18, 512)
        report = torch.tensor([[0, 1, 2, 3, 0]])
        altered = torch.tensor([[0, 1, 7, 8, 0]])
        with torch.no_grad():
            original = decoder(None, visual, report, findings)
            changed = decoder(None, visual, altered, findings)
        torch.testing.assert_close(original[:, :2], changed[:, :2])
        self.assertFalse(torch.allclose(original[:, 2:], changed[:, 2:]))
