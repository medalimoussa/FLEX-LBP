"""The compiled C descriptor (flexlbp.compiled) against the PyTorch layer; skipped without a C compiler."""
import shutil
import unittest

import torch

import flexlbp
from tests.test_layer import perturbed

HAVE_CC = any(shutil.which(c) for c in ("gcc", "clang", "cc"))


@unittest.skipUnless(HAVE_CC, "no C compiler (gcc or clang) found")
class TestCompiled(unittest.TestCase):
    def setUp(self):
        from flexlbp.compiled import CompiledFLEXLBP
        torch.manual_seed(1)
        self.layer = perturbed("all_joint", seed=3).eval()        # non-trivial geometry, thresholds and colors
        self.fast = CompiledFLEXLBP(self.layer)
        self.x = torch.rand(4, 3, 96, 96)

    def test_counts_match_the_layer(self):
        n = self.x.shape[2] * self.x.shape[3]
        with torch.no_grad():
            ref = torch.cat([self.layer.branches[b](self.layer.color[b](self.x)) for b in flexlbp.BRANCHES], 1)
        ref = ref.mul(n).round().long()
        changed = (self.fast.counts(self.x).long() - ref).abs().sum() / 2   # codes that landed in another bin
        self.assertLess(float(changed) / (self.x.shape[0] * 54 * n), 1e-4)

    def test_outputs_match_the_layer(self):
        with torch.no_grad():
            z = self.layer(self.x)
        self.assertEqual(tuple(self.fast(self.x).shape), (4, 13824))
        self.assertLess(float((self.fast(self.x) - z).abs().max()), 1e-3)
        zpp = flexlbp.postprocess(z.double()).float()
        self.assertLess(float((self.fast.describe_postprocessed(self.x) - zpp).abs().max()), 1e-3)

    def test_timing_returns_one_value_per_image(self):
        ms = self.fast.time_per_image(self.x)
        self.assertEqual(len(ms), 4)
        self.assertTrue(all(t > 0 for t in ms))

    def test_rejects_too_small_images(self):
        with self.assertRaises(ValueError):
            self.fast(torch.rand(1, 3, 12, 12))


if __name__ == "__main__":
    unittest.main()
