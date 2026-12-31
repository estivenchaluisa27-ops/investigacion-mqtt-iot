import unittest

import numpy as np
import pandas as pd

from src.fase1_v31_doors_eval import (
    COMPARATORS,
    SIMPLE_METHODS,
    decide_doors,
    simple_scores,
)
from src.features import FEATURE_NAMES


def _paired_rows(delta_by_method, ci_lo_by_method, recall_a=0.5):
    rows = []
    for method in COMPARATORS:
        rows.append({
            "subset": "global",
            "contrast": f"vae_elbo_b03-{method}",
            "seed": -1,
            "n": 100,
            "recall_a": recall_a,
            "recall_b": recall_a - delta_by_method.get(method, 0.10),
            "mean_delta": delta_by_method.get(method, 0.10),
            "ci95_lo": ci_lo_by_method.get(method, 0.02),
            "ci95_hi": 0.20,
        })
    return pd.DataFrame(rows)


class TestDoorsEval(unittest.TestCase):
    def test_decide_doors_positive_requires_all_and_fa(self):
        paired = _paired_rows({}, {})
        d = decide_doors(paired, fa_control_ok=True)
        self.assertTrue(d["door2_positive_superiority"])
        self.assertFalse(d["door1_triggered"])
        self.assertEqual(d["verdict"], "puertas_cerradas_positivo")
        d_fail = decide_doors(paired, fa_control_ok=False)
        self.assertFalse(d_fail["door2_positive_superiority"])
        self.assertEqual(d_fail["verdict"],
                         "puertas_cerradas_negativo_sin_superioridad")

    def test_decide_doors_simple_rule_match_triggers_door1(self):
        paired = _paired_rows({"subscribe_rate": 0.0},
                              {"subscribe_rate": -0.05})
        d = decide_doors(paired, fa_control_ok=True)
        self.assertTrue(d["door1_triggered"])
        self.assertFalse(d["door2_positive_superiority"])
        self.assertIsNotNone(d["best_comparator_by_recall"])

    def test_simple_scores_columns_and_two_sided_payload(self):
        row = {name: 0.0 for name in FEATURE_NAMES}
        row["subscribe_rate"] = 0.5
        row["distinct_topics"] = 3.0
        row["topic_entropy"] = 1.2
        row["payload_len_mean"] = 30.0
        row["payload_len_std"] = 5.0
        df = pd.DataFrame([row])
        mean = np.zeros(len(FEATURE_NAMES))
        std = np.ones(len(FEATURE_NAMES))
        mean[list(FEATURE_NAMES).index("payload_len_mean")] = 25.0
        std[list(FEATURE_NAMES).index("payload_len_mean")] = 2.5
        scores = simple_scores(df, {"mean": mean, "std": std})
        self.assertEqual(set(scores), set(SIMPLE_METHODS))
        self.assertEqual(scores["subscribe_presence"][0], 1.0)
        self.assertAlmostEqual(scores["abs_z_payload_len_mean"][0], 2.0)


if __name__ == "__main__":
    unittest.main()
