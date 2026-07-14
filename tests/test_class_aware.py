from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "artigo3"))

from class_aware_analysis import (  # noqa: E402
    attention_overlap,
    class_aware_bag_rows,
    class_aware_summary,
    class_aware_vs_original_summary,
)
from models.class_aware_hopfield_pooling_mil import ClassAwareHopfieldPoolingMIL  # noqa: E402
from run_artigo3_experiments import METHOD_CHOICES, METHODS, build_model, forward_batch  # noqa: E402
from statistical_tests import class_aware_wilcoxon_tests  # noqa: E402


class ClassAwareModelTests(unittest.TestCase):
    def _inputs(self):
        bags = torch.randn(2, 5, 6)
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
        labels = torch.tensor([0.0, 1.0])
        return bags, mask, labels

    def test_forward_shapes_for_all_k_and_padding(self) -> None:
        bags, mask, labels = self._inputs()
        for k in [1, 2, 4]:
            model = ClassAwareHopfieldPoolingMIL(6, hidden_dim=8, num_heads=2, num_class_queries=k)
            output = model(bags, mask=mask, labels=labels, return_attention=True)
            self.assertEqual(output["query_pos"].shape, (k, 8))
            self.assertEqual(output["query_neg"].shape, (k, 8))
            self.assertEqual(output["positive_attention"].shape, (2, k, 5))
            self.assertTrue(torch.allclose(output["positive_attention"].sum(-1), torch.ones(2, k), atol=1e-6))
            self.assertEqual(float(output["negative_attention"][1, :, 3:].abs().max()), 0.0)

    def test_evidence_difference_and_gradients(self) -> None:
        bags, mask, labels = self._inputs()
        model = ClassAwareHopfieldPoolingMIL(6, hidden_dim=8, num_heads=2, num_class_queries=2)
        output = model(bags, mask=mask, labels=labels)
        self.assertTrue(torch.allclose(output["logits"], output["positive_score"] - output["negative_score"]))
        nn.BCEWithLogitsLoss()(output["logits"], labels).backward()
        gradients = model.pooling.pooling_weights.grad.squeeze(0)
        self.assertGreater(float(gradients[:2].abs().sum()), 0.0)
        self.assertGreater(float(gradients[2:].abs().sum()), 0.0)

    def test_permutation_invariance(self) -> None:
        bags, mask, labels = self._inputs()
        model = ClassAwareHopfieldPoolingMIL(6, hidden_dim=8, num_heads=2, num_class_queries=2).eval()
        permutation = torch.tensor([2, 0, 4, 1, 3])
        with torch.no_grad():
            original = model(bags, mask=mask, labels=labels, return_attention=True)
            permuted = model(bags[:, permutation], mask=mask[:, permutation], labels=labels, return_attention=True)
        self.assertTrue(torch.allclose(original["logits"], permuted["logits"], atol=1e-5))
        inverse = torch.argsort(permutation)
        self.assertTrue(torch.allclose(original["positive_attention"], permuted["positive_attention"][:, :, inverse], atol=1e-5))

    def test_margin_loss(self) -> None:
        model = ClassAwareHopfieldPoolingMIL(2, hidden_dim=4, num_class_queries=1, margin_value=1.0)
        zero = model.margin_loss(torch.tensor([2.0, 0.0]), torch.tensor([0.0, 2.0]), torch.tensor([1.0, 0.0]))
        violation = model.margin_loss(torch.zeros(2), torch.zeros(2), torch.tensor([1.0, 0.0]))
        self.assertEqual(float(zero), 0.0)
        self.assertEqual(float(violation), 1.0)

    def test_diversity_loss_uses_ordered_pairs(self) -> None:
        model = ClassAwareHopfieldPoolingMIL(2, hidden_dim=4, num_class_queries=2)
        with torch.no_grad():
            model.pooling.pooling_weights[0, 0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
            model.pooling.pooling_weights[0, 1] = torch.tensor([1.0, 0.0, 0.0, 0.0])
            model.pooling.pooling_weights[0, 2] = torch.tensor([1.0, 0.0, 0.0, 0.0])
            model.pooling.pooling_weights[0, 3] = torch.tensor([0.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(float(model.diversity_loss().detach()), 2.0, places=6)

    def test_concat_mode_and_runner_adapter(self) -> None:
        hparams = {"hidden_dim": 8, "dropout": 0.0, "num_heads": 1, "normalize_patterns": True}
        config = {"num_class_queries": 2, "classifier_mode": "concat", "use_margin_loss": False,
                  "use_diversity_loss": False, "margin_lambda": 0.0, "diversity_lambda": 0.0, "margin_value": 1.0}
        model = build_model("class_aware_hopfield_pooling", 6, hparams, class_aware_config=config)
        bags, mask, labels = self._inputs()
        batch = {"bags": bags, "mask": mask, "labels": labels}
        output = forward_batch(model, batch, "cpu", return_attention=True)
        self.assertEqual(output["logits"].shape, (2,))
        self.assertFalse(torch.allclose(output["logits"], output["evidence_gap"]))


class ClassAwareMetricAndAnalysisTests(unittest.TestCase):
    def test_overlap_entropy_and_k90(self) -> None:
        positive = np.array([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]])
        negative = np.array([[0.0, 0.5, 0.5], [0.0, 0.5, 0.5]])
        self.assertAlmostEqual(attention_overlap(positive, negative), 0.5)
        result = {"y_true": np.array([1]), "positive_score": np.array([2.0]), "negative_score": np.array([1.0]),
                  "evidence_gap": np.array([1.0]), "positive_attention_weights": [positive],
                  "negative_attention_weights": [negative]}
        row = class_aware_bag_rows(result)[0]
        self.assertAlmostEqual(row["positive_attention_entropy"], np.log(2), places=6)
        self.assertEqual(row["positive_k90"], 2)
        self.assertAlmostEqual(row["positive_k90_ratio"], 2 / 3)

    def test_partial_analysis_and_wilcoxon(self) -> None:
        rows = []
        for seed in [1, 2]:
            for method, auc in [("hopfield_pooling_original", .7), ("hopfield_pooling_class_aware_k1", .8)]:
                rows.append({"dataset": "tiger", "seed": seed, "method": method, "auc": auc, "f1": .6,
                             "balanced_accuracy": .6, "accuracy": .6, "average_precision": auc,
                             "num_class_queries": 1 if "class_aware" in method else np.nan,
                             "use_margin_loss": False, "use_diversity_loss": False})
        records = pd.DataFrame(rows)
        summary = class_aware_summary(records)
        comparison = class_aware_vs_original_summary(records)
        tests = class_aware_wilcoxon_tests(records)
        self.assertEqual(len(summary), 1)
        self.assertAlmostEqual(comparison.iloc[0]["delta_auc"], .1)
        present = tests[tests["comparison"].str.startswith("hopfield_pooling_class_aware_k1")]
        self.assertTrue((present["n_pairs"] == 2).all())
        missing = tests[tests["comparison"].str.startswith("hopfield_pooling_class_aware_k4")]
        self.assertTrue((missing["status"] == "insufficient_pairs").all())

    def test_old_default_method_list_is_preserved(self) -> None:
        self.assertNotIn("hopfield_pooling_class_aware_k1", METHODS)
        self.assertIn("hopfield_pooling_class_aware_k1", METHOD_CHOICES)


if __name__ == "__main__":
    unittest.main()
