"""Pruebas del contrato de sobre MQTT y de las 12 caracteristicas.

Ejecutar desde la raiz del repo:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import math
import unittest

from src.features import (
    FEATURE_NAMES,
    WINDOW_SIZE,
    SlidingWindowFeatures,
    compute_features,
    features_to_dict,
    parse_envelope,
)


def env(i: int, **overrides):
    base = {
        "source_client": "sensor_temp",
        "topic": "lab/temp",
        "qos": 0,
        "retain": 0,
        "payload_len": 20,
        "ts": i * 1000,
        "session_event": "publish",
    }
    base.update(overrides)
    return base


class TestContract(unittest.TestCase):
    def test_feature_names_frozen(self):
        self.assertEqual(len(FEATURE_NAMES), 12)
        self.assertEqual(WINDOW_SIZE, 50)
        self.assertEqual(
            FEATURE_NAMES,
            (
                "publish_rate",
                "subscribe_rate",
                "inter_arrival_mean_ms",
                "inter_arrival_std_ms",
                "topic_len_mean",
                "topic_depth_mean",
                "distinct_topics",
                "topic_entropy",
                "qos_mean",
                "retain_ratio",
                "payload_len_mean",
                "payload_len_std",
            ),
        )

    def test_parse_valid_envelope(self):
        e = parse_envelope(env(0, source_client="s1", topic="lab/temp/hum", qos=1, retain=1, payload_len=12, session_event="subscribe"))
        self.assertEqual(e.topic, "lab/temp/hum")
        self.assertEqual(e.qos, 1)
        self.assertEqual(e.retain, 1)
        self.assertEqual(e.payload_len, 12)
        self.assertEqual(e.session_event, "subscribe")

    def test_rejects_missing_fields(self):
        raw = env(0)
        del raw["topic"]
        with self.assertRaises(ValueError):
            parse_envelope(raw)

    def test_rejects_invalid_values(self):
        for bad in (
            {"qos": 3},
            {"qos": -1},
            {"retain": 2},
            {"payload_len": -1},
            {"session_event": "otro"},
            {"topic": ""},
            {"topic": "x" * 64},
            {"ts": -1},
            {"ts": float("nan")},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_envelope(env(0, **bad))

    def test_rejects_non_monotonic_ts(self):
        seq = [parse_envelope(env(0)), parse_envelope(env(2)), parse_envelope(env(1))]
        with self.assertRaises(ValueError):
            compute_features(seq)


class TestFeatures(unittest.TestCase):
    def test_sliding_window_emits_at_50(self):
        ext = SlidingWindowFeatures()
        for i in range(WINDOW_SIZE - 1):
            self.assertIsNone(ext.push(env(i)))
        vec = ext.push(env(WINDOW_SIZE - 1))
        self.assertIsNotNone(vec)
        self.assertEqual(len(vec), 12)
        self.assertTrue(all(math.isfinite(v) for v in vec))

    def test_normal_window_exact_values(self):
        seq = [parse_envelope(env(i)) for i in range(50)]
        values = dict(zip(FEATURE_NAMES, compute_features(seq)))
        self.assertAlmostEqual(values["publish_rate"], 50 / 49.0, places=6)
        self.assertAlmostEqual(values["subscribe_rate"], 0.0)
        self.assertAlmostEqual(values["inter_arrival_mean_ms"], 1000.0)
        self.assertAlmostEqual(values["inter_arrival_std_ms"], 0.0)
        self.assertAlmostEqual(values["topic_len_mean"], 8.0)      # len("lab/temp")
        self.assertAlmostEqual(values["topic_depth_mean"], 2.0)    # "lab" y "temp"
        self.assertAlmostEqual(values["distinct_topics"], 1.0)
        self.assertAlmostEqual(values["topic_entropy"], 0.0)
        self.assertAlmostEqual(values["qos_mean"], 0.0)
        self.assertAlmostEqual(values["retain_ratio"], 0.0)
        self.assertAlmostEqual(values["payload_len_mean"], 20.0)
        self.assertAlmostEqual(values["payload_len_std"], 0.0)

    def test_flood_like_window(self):
        seq = []
        for i in range(50):
            seq.append(
                parse_envelope(
                    env(
                        i,
                        ts=i * 20,                         # 20 ms entre mensajes
                        source_client=f"attacker_{i % 5}",
                        topic=f"lab/cmd/{i % 5}",          # 5 topicos distintos
                        qos=(0, 1, 2)[i % 3],
                        retain=1 if i % 5 == 0 else 0,
                        payload_len=10 + i,
                        session_event="publish" if i < 40 else "subscribe",
                    )
                )
            )
        v = dict(zip(FEATURE_NAMES, compute_features(seq)))
        span_s = 49 * 20 / 1000.0
        self.assertAlmostEqual(v["publish_rate"], 40 / span_s, places=6)
        self.assertAlmostEqual(v["subscribe_rate"], 10 / span_s, places=6)
        self.assertAlmostEqual(v["inter_arrival_mean_ms"], 20.0)
        self.assertAlmostEqual(v["inter_arrival_std_ms"], 0.0)
        self.assertEqual(v["distinct_topics"], 5.0)
        self.assertAlmostEqual(v["topic_entropy"], math.log2(5), places=6)
        # i % 3 sobre 50 elementos: 17 ceros, 17 unos y 16 doses -> 49/50
        self.assertAlmostEqual(v["qos_mean"], 49 / 50.0, places=6)
        self.assertAlmostEqual(v["retain_ratio"], 10 / 50.0, places=6)
        self.assertAlmostEqual(v["payload_len_mean"], sum(10 + i for i in range(50)) / 50.0)
        self.assertGreater(v["payload_len_std"], 0.0)
        # topic "lab/cmd/k": len=9, depth=3
        self.assertAlmostEqual(v["topic_len_mean"], 9.0)
        self.assertAlmostEqual(v["topic_depth_mean"], 3.0)
        self.assertEqual(v["publish_rate"] > 19.0, True)  # 40/0.98 ~ 40.8/s

    def test_features_to_dict_requires_12(self):
        with self.assertRaises(ValueError):
            features_to_dict([1.0, 2.0])
        d = features_to_dict([float(i) for i in range(12)])
        self.assertEqual(tuple(d.keys()), FEATURE_NAMES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
