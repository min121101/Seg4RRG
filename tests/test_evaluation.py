import unittest

import torch

from modules.metrics import MeanDice


class EvaluationTests(unittest.TestCase):
    def test_split_wide_dice_ignores_batch_boundaries(self):
        reference = torch.ones(2, 4, 2, 2)
        reference[:, 3] = 0
        logits = torch.ones_like(reference)
        logits[:, 3] = -1
        logits[1, 0] = -1
        together, apart = MeanDice(), MeanDice()
        together.update(logits, reference)
        for i in range(2):
            apart.update(logits[i:i+1], reference[i:i+1])
        self.assertEqual(together.result(), apart.result())
        self.assertAlmostEqual(apart.result()["mDice"], (2 / 3 + 3) / 4)
