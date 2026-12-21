"""LoRA and distillation: the adapter starts as a no-op, only it trains, KD is a real loss."""
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from fitcheck.model import SmallCNN
from fitcheck.compress import LoRALinear, apply_lora, distill_loss, trainable_params


class CompressTest(unittest.TestCase):
    def test_lora_starts_as_a_noop(self):
        base = nn.Linear(8, 4)
        lora = LoRALinear(base)
        x = torch.randn(5, 8)
        self.assertTrue(torch.allclose(lora(x), base(x)))

    def test_lora_update_changes_the_output(self):
        base = nn.Linear(8, 4)
        lora = LoRALinear(base)
        with torch.no_grad():
            lora.b.normal_()
        self.assertFalse(torch.allclose(lora(torch.randn(5, 8)), torch.zeros(5, 4)))

    def test_apply_lora_freezes_the_base_and_stays_small(self):
        model = SmallCNN()
        apply_lora(model)
        t, n, pct = trainable_params(model)
        self.assertLess(pct, 5.0)
        self.assertGreater(t, 0)
        frozen = [p for name, p in model.named_parameters() if "a" not in name and "b" not in name]
        self.assertTrue(all(not p.requires_grad for p in frozen))

    def test_distill_loss_alpha_zero_is_plain_ce(self):
        s, t, y = torch.randn(6, 10), torch.randn(6, 10), torch.randint(0, 10, (6,))
        self.assertTrue(torch.allclose(distill_loss(s, t, y, alpha=0.0), F.cross_entropy(s, y)))

    def test_distill_loss_is_zero_when_student_matches_teacher(self):
        logits = torch.randn(6, 10)
        y = logits.argmax(1)
        loss = distill_loss(logits.clone(), logits, y, alpha=1.0)
        self.assertAlmostEqual(float(loss), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
