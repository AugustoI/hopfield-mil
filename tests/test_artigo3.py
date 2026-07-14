from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "artigo3"))

from config import DATASETS  # noqa: E402
from entropy_analysis import association_entropy, entropy_regularized_loss  # noqa: E402
from metrics import binary_classification_metrics  # noqa: E402
from models.hopfield_pooling_mil import HopfieldPoolingMIL  # noqa: E402
from run_artigo3_experiments import apply_threshold, load_artigo2_baselines  # noqa: E402
from statistical_tests import paired_wilcoxon_tests  # noqa: E402
from threshold_calibration import calibrate_threshold  # noqa: E402


class ThresholdTests(unittest.TestCase):
    def test_tie_breaks_by_balanced_accuracy_then_smallest_threshold(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.2, 0.4, 0.6, 0.8])
        result = calibrate_threshold(y_true, y_prob, np.array([0.41, 0.50, 0.59]))
        self.assertEqual(result.threshold, 0.41)

    def test_threshold_does_not_change_ranking_metrics_or_loss(self) -> None:
        base = {
            "y_true": np.array([0, 0, 1, 1]), "y_prob": np.array([0.1, 0.6, 0.7, 0.8]),
            "loss": 0.42, "bag_ids": np.arange(4), "bag_sizes": np.ones(4), "attention_weights": [],
        }
        low, high = apply_threshold(base, 0.3), apply_threshold(base, 0.75)
        for key in ["auc", "average_precision", "loss"]:
            self.assertAlmostEqual(low["metrics"][key], high["metrics"][key])


class EntropyAndBetaTests(unittest.TestCase):
    def test_entropy_modes_have_opposite_regularization_signs(self) -> None:
        association = torch.tensor([[[[0.5, 0.5, 0.0]]]], requires_grad=True)
        entropy = association_entropy(association)
        bce = torch.tensor(2.0, requires_grad=True)
        minimized = entropy_regularized_loss(bce, entropy, 0.1, "minimize")
        maximized = entropy_regularized_loss(bce, entropy, 0.1, "maximize")
        self.assertGreater(float(minimized.detach()), float(bce.detach()))
        self.assertLess(float(maximized.detach()), float(bce.detach()))

    def test_learnable_beta_is_positive_differentiable_and_restorable(self) -> None:
        torch.manual_seed(3)
        model = HopfieldPoolingMIL(4, hidden_dim=8, num_heads=2, learnable_beta=True, beta_initial=1.0)
        bags = torch.randn(2, 5, 4)
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
        output = model(bags, mask=mask, return_attention=True, return_association=True)
        loss = nn.BCEWithLogitsLoss()(output["logits"], torch.tensor([0.0, 1.0]))
        loss.backward()
        self.assertAlmostEqual(float(model.current_beta().detach()), 1.0, places=6)
        self.assertIsNotNone(model.raw_beta.grad)
        self.assertTrue(torch.isfinite(model.raw_beta.grad))
        self.assertTrue(torch.allclose(output["association"].sum(-1), torch.ones_like(output["association"].sum(-1)), atol=1e-5))
        state = {key: value.clone() for key, value in model.state_dict().items()}
        with torch.no_grad():
            model.raw_beta.add_(2.0)
        model.load_state_dict(state)
        self.assertAlmostEqual(float(model.current_beta().detach()), 1.0, places=6)


class StatisticsAndBaselineTests(unittest.TestCase):
    def test_wilcoxon_handles_zero_and_insufficient_pairs(self) -> None:
        rows = []
        for seed in [1, 2]:
            for method in ["hopfield_pooling_original", "attention_mil_original"]:
                rows.append({"dataset": "tiger", "seed": seed, "method": method, "auc": .7, "f1": .6, "accuracy": .6, "balanced_accuracy": .6})
        table = paired_wilcoxon_tests(pd.DataFrame(rows))
        zero = table[(table["comparison"].str.startswith("hopfield_pooling_original")) & (table["dataset_scope"] == "tiger")]
        self.assertTrue((zero["status"] == "all_zero_differences").all())
        missing = table[table["comparison"].str.startswith("hopfield_pooling_learnable_beta")]
        self.assertTrue((missing["status"] == "insufficient_pairs").all())

    def test_baseline_loader_ignores_old_seed_and_does_not_modify_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); results = root / "results"; rows = []
            for dataset in DATASETS:
                for method in ["attention_mil", "hopfield_pooling"]:
                    config_id = f"{dataset}_{method}"
                    path = results / method / dataset / config_id
                    path.mkdir(parents=True)
                    config = {"seed": 999, "hidden_dim": 64, "dropout": 0.0, "learning_rate": 1e-3, "weight_decay": 0.0,
                              "attention_dim": 64, "gated_attention": False, "num_heads": 1, "num_queries": 1,
                              "update_steps": 1, "scaling": 1.0, "normalize_patterns": True}
                    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
                    rows.append({"dataset": dataset, "method": method, "best_config": config_id})
            summary = root / "best.csv"; pd.DataFrame(rows).to_csv(summary, index=False)
            before = summary.read_bytes()
            loaded = load_artigo2_baselines(results, summary)
            self.assertNotIn("seed", loaded[("tiger", "attention_mil")])
            self.assertEqual(before, summary.read_bytes())


if __name__ == "__main__":
    unittest.main()
