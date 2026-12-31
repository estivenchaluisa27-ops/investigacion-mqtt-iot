"""Pruebas de la auditoria exploratoria L2 (Enmienda 29)."""
from __future__ import annotations

import unittest

import pandas as pd

from src.fase1_v3_l2_audit import _pi3_stats, _summarize_topic_audit, _topic_audit_events


def _pub(cid: str, topic: str, i: int) -> dict:
    return {"packet_type": "PUBLISH", "direction": "c2b",
            "client_id": cid, "topic": topic, "seq": i}


class TestL2Audit(unittest.TestCase):
    def test_topic_audit_detects_novel_after_warmup_and_split(self):
        events = []
        for i in range(60):
            events.append(_pub("c1", "lab/c1/t0" if i % 2 == 0 else "lab/c1/t1", i))
        for i in range(60, 100):
            events.append(_pub("c1", f"lab/c1/c{(i - 60) % 3}", i))
        for i in range(100):
            events.append(_pub("c2", "lab/c2/t0", 1000 + i))
        audit = _topic_audit_events(events, split_at=60)
        rows = {r["client_id"]: r for r in audit["rows"]}
        self.assertEqual(rows["c1"]["novel_pubs_post_warmup"], 40)
        self.assertEqual(rows["c1"]["novel_topic_count_post_warmup"], 3)
        self.assertEqual(rows["c1"]["new_topics_in_post"], 3)
        self.assertEqual(rows["c1"]["post_pubs_on_new_topics_frac"], 1.0)
        self.assertEqual(rows["c2"]["novel_pubs_post_warmup"], 0)
        summary = _summarize_topic_audit(audit, split=True)
        self.assertEqual(summary["clients_with_novel_after_warmup"], 1)
        self.assertEqual(summary["n_clients"], 2)

    def test_pi3_counts_windows_with_three_topics(self):
        df = pd.DataFrame({
            "distinct_topics": [1.0, 2.0, 3.0, 4.0],
            "topic_entropy": [0.0, 0.5, 1.6, 1.7],
        })
        s = _pi3_stats(df)
        self.assertEqual(s["n_windows"], 4)
        self.assertEqual(s["pi3_ge3"], 0.5)
        self.assertEqual(s["pi3_ge3_entropy_ge15"], 0.5)
        self.assertEqual(s["frac_ge4"], 0.25)


if __name__ == "__main__":
    unittest.main()
