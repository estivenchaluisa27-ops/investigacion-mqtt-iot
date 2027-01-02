"""Pruebas unitarias de la Enmienda 47 FL (unittest, sin entrenar).

Cubren las funciones puras: escaladores (local y agregado solo con
estadisticos suficientes), promedio FedAvg ponderado, umbrales tau_k,
metricas por cliente, Delta pareado por cliente y bootstrap (estratificado por
celda y ponderado por horas), veredicto, y la tabla de particiones v47.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.fase1_tau_protocol import threshold_at_fa_per_hour
from src.fase1_v47_fl import (
    ALL_CELLS,
    DELTA_COV_MIN,
    DELTA_FAH_MARGIN,
    PRIMARY_CELLS,
    aggregate_scaler_stats,
    build_delta_tables,
    client_coverage,
    client_fa_rate,
    scaler_fit,
    scaler_stats,
    standardize,
    stratified_cell_bootstrap_ci,
    summarize_deltas,
    thresholds_for_nodes,
    verdict,
    weighted_average_weights,
    weighted_delta_bootstrap_ci,
)
from src.fase1_v47_partition import ROOT, eta2

PARTITION = ROOT / "out" / "fase1_v47_fl" / "partition_v47.json"


class TestScalers(unittest.TestCase):
    def test_scaler_fit_sigma_zero_scale_one(self):
        X = np.array([[1.0, 5.0, 2.0], [3.0, 5.0, 4.0], [5.0, 5.0, 6.0]])
        mean, var, scale = scaler_fit(X)
        np.testing.assert_allclose(mean, [3.0, 5.0, 4.0])
        np.testing.assert_allclose(var, [8 / 3, 0.0, 8 / 3])
        self.assertEqual(scale[1], 1.0)
        np.testing.assert_allclose(scale[[0, 2]], np.sqrt(8 / 3))

    def test_scaler_fit_near_constant_below_1e8(self):
        X = np.array([[1.0], [1.0 + 1e-12], [1.0 - 1e-12]])
        _, _, scale = scaler_fit(X)
        self.assertEqual(scale[0], 1.0)

    def test_aggregate_equals_pooled_stats(self):
        rng = np.random.default_rng(0)
        parts = [rng.normal(3, 2, (17, 4)), rng.normal(-1, 5, (9, 4)),
                 rng.normal(0, 0.5, (31, 4))]
        parts[1][:, 0] = 7.0  # columna constante en un nodo, no global
        stats = [scaler_stats(p) for p in parts]
        mean, var, scale = aggregate_scaler_stats(stats)
        pool = np.concatenate(parts)
        np.testing.assert_allclose(mean, pool.mean(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(var, pool.var(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(scale, np.where(np.sqrt(pool.var(axis=0)) < 1e-8,
                                                   1.0, pool.std(axis=0)), rtol=1e-12)

    def test_aggregate_only_uses_sufficient_statistics(self):
        a = {"n": 10, "mean": np.array([2.0, 4.0]), "var": np.array([1.0, 4.0])}
        b = {"n": 30, "mean": np.array([6.0, 0.0]), "var": np.array([9.0, 1.0])}
        mean, var, scale = aggregate_scaler_stats([a, b])
        # medias: (10*2+30*6)/40=5 ; (10*4+30*0)/40=1
        np.testing.assert_allclose(mean, [5.0, 1.0])
        # var pooled con términos de heterogeneidad:
        # f0: .25*(1+9) + .75*(9+1) = 10 ; f1: .25*(4+9) + .75*(1+1) = 4.75
        np.testing.assert_allclose(var, [10.0, 4.75])
        self.assertEqual(scale.shape, (2,))

    def test_standardize_zero_mean_unit_std(self):
        X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        m, _, s = scaler_fit(X)
        Z = standardize(X, m, s)
        np.testing.assert_allclose(Z.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(Z.std(axis=0), 1.0, atol=1e-12)

    def test_weighted_average_weights(self):
        w1 = [np.array([1.0, 3.0]), np.array([2.0])]
        w2 = [np.array([5.0, 7.0]), np.array([8.0])]
        avg = weighted_average_weights([w1, w2], [1, 3])
        np.testing.assert_allclose(avg[0], [4.0, 6.0])
        np.testing.assert_allclose(avg[1], [6.5])
        with self.assertRaises(ValueError):
            weighted_average_weights([w1], [0])


class TestThresholds(unittest.TestCase):
    def test_tie_aware_and_supported_alarms(self):
        s0 = np.linspace(0.0, 1.0, 100)
        s1 = np.linspace(0.0, 3.0, 50)
        hours = [10.0, 15.0]
        th = thresholds_for_nodes([s0, s1], hours)
        self.assertEqual(th["alarms_supported"], [8, 12])  # floor(0.8*h)
        tau0 = th["tau_tie_0p8"][0]
        self.assertEqual(int(np.sum(s0 >= tau0)), 8)
        self.assertEqual(tau0, threshold_at_fa_per_hour(s0, 10.0, 0.8))
        self.assertAlmostEqual(th["tau_p95"][1], float(np.percentile(s1, 95)))


class TestClientMetrics(unittest.TestCase):
    def test_client_coverage_and_fa_rate(self):
        post = pd.DataFrame({
            "client_id": ["a", "a", "a", "b", "b"],
            "cell": ["flood|L0"] * 5,
        })
        scores = np.array([0.5, 0.1, 0.2, 0.9, 0.9])
        tau = [0.25]
        node_map = {"a": 0, "b": 0}
        cov = client_coverage(post, scores, tau, node_map).set_index("client_id")
        self.assertAlmostEqual(cov.loc["a", "coverage"], 1 / 3)
        self.assertAlmostEqual(cov.loc["b", "coverage"], 1.0)
        self.assertEqual(int(cov.loc["a", "n_post_windows"]), 3)
        test = pd.DataFrame({
            "client_id": ["x", "x", "y", "y"],
            "window_start_ms": [0.0, 1000.0, 0.0, 2000.0],
            "window_end_ms": [1000.0, 2000.0, 2000.0, 4000.0],
        })
        fa = client_fa_rate(test, np.array([0.3, 0.1, 0.5, 0.6]),
                            [0.25], {"x": 0, "y": 0}).set_index("client_id")
        self.assertEqual(int(fa.loc["x", "fa_count"]), 1)
        self.assertEqual(int(fa.loc["y", "fa_count"]), 2)
        self.assertAlmostEqual(fa.loc["x", "hours"], 2000.0 / 3.6e6)
        self.assertAlmostEqual(fa.loc["y", "fa_rate"], 2 / (4000.0 / 3.6e6))


def _synthetic_rows(delta_cov_by_cell: dict, delta_fa: float, seeds=(42, 43),
                    n_cell=10, n_ben=6) -> pd.DataFrame:
    rows = []
    for cell in ALL_CELLS:
        for i in range(n_cell):
            cid = f"{cell}-{i}"
            d = delta_cov_by_cell.get(cell, 0.0)  # en pp
            for s in seeds:
                loc = 0.5
                fed = loc + d / 100.0
                for m, v in (("local", loc), ("fedavg", fed)):
                    rows.append({"partition": "p", "seed": s, "method": m,
                                 "client_id": cid, "cell": cell, "node": 0,
                                 "metric": "coverage", "value": v, "hours": np.nan})
    for i in range(n_ben):
        cid = f"ben-{i}"
        h = 1.0 + 0.5 * i
        for s in seeds:
            loc, fed = 0.5, 0.5 + delta_fa
            for m, v in (("local", loc / h), ("fedavg", fed / h)):
                rows.append({"partition": "p", "seed": s, "method": m,
                             "client_id": cid, "cell": "benign", "node": 0,
                             "metric": "fa_rate", "value": v, "hours": h})
    return pd.DataFrame(rows)


class TestDeltasAndBootstrap(unittest.TestCase):
    def test_delta_point_estimates_and_weighted(self):
        cells = {c: (1.0 if c == "flood|L0" else -2.0) for c in PRIMARY_CELLS}
        cells["compromised|L2"] = 99.0  # control nulo fuera del primario
        df = _synthetic_rows(cells, delta_fa=0.4)
        tables = build_delta_tables(df)
        res = summarize_deltas(tables, PRIMARY_CELLS)
        self.assertAlmostEqual(res["coverage_primary"]["estimate"],
                               float(np.mean(list(cells[c] for c in PRIMARY_CELLS))))
        self.assertEqual(res["coverage_primary"]["n_clients"], 80)
        self.assertEqual(res["coverage_primary"]["n_cells"], 8)
        # Delta FA/h ponderado por horas = diferencia de FA/h agrupada:
        # rate delta por cliente = 0.4 / h  =>  sum(h * 0.4/h) / sum(h) = 0.4*6/sum(h)
        h_sum = sum(1.0 + 0.5 * i for i in range(6))
        self.assertAlmostEqual(res["fah_primary"]["estimate"], 0.4 * 6 / h_sum)
        self.assertAlmostEqual(res["delta_coverage_by_seed"]["42"],
                               res["coverage_primary"]["estimate"])
        # celdas: 9 en total, con compromised|L2
        self.assertEqual(len(res["delta_coverage_by_cell"]), 9)
        self.assertAlmostEqual(res["delta_coverage_by_cell"]["compromised|L2"]["mean_delta"],
                               99.0)
        # con todas las celdas el estimador cambia (peso igual por celda)
        res_all = summarize_deltas(tables, ALL_CELLS)
        self.assertEqual(res_all["coverage_primary"]["n_clients"], 90)

    def test_bootstrap_is_deterministic_and_contains_estimate(self):
        rng = np.random.default_rng(1)
        rows = []
        for cell in ALL_CELLS:
            for i in range(10):
                cid = f"{cell}-{i}"
                for s in (42, 43):
                    d = rng.normal(2.0, 3.0)  # pp
                    for m, v in (("local", 0.5), ("fedavg", 0.5 + d / 100.0)):
                        rows.append({"seed": s, "method": m, "client_id": cid,
                                     "cell": cell, "metric": "coverage",
                                     "value": v, "hours": np.nan})
        df = pd.DataFrame(rows)
        t = build_delta_tables(df)
        prim = t["coverage"][t["coverage"]["cell"].isin(PRIMARY_CELLS)]
        a = stratified_cell_bootstrap_ci(prim, PRIMARY_CELLS, n_boot=2000, seed=7)
        b = stratified_cell_bootstrap_ci(prim, PRIMARY_CELLS, n_boot=2000, seed=7)
        self.assertEqual(a, b)
        self.assertLessEqual(a["ci_lo"], a["estimate"])
        self.assertGreaterEqual(a["ci_hi"], a["estimate"])
        self.assertEqual(a["n_clients"], 80)
        # cambiar la semilla del bootstrap cambia el IC
        c = stratified_cell_bootstrap_ci(prim, PRIMARY_CELLS, n_boot=2000, seed=8)
        self.assertNotEqual(a["ci_lo"], c["ci_lo"])

    def test_weighted_bootstrap_fah(self):
        df = pd.DataFrame({"client_id": [f"b{i}" for i in range(4)],
                           "hours": [1.0, 2.0, 3.0, 4.0],
                           "delta": [1.0, 0.0, 0.0, 0.0]})
        out = weighted_delta_bootstrap_ci(df, n_boot=500, seed=3)
        self.assertAlmostEqual(out["estimate"], 1.0 / 10.0)
        self.assertEqual(out["n_clients"], 4)
        self.assertAlmostEqual(out["hours"], 10.0)
        self.assertLessEqual(out["ci_lo"], out["estimate"])
        self.assertGreaterEqual(out["ci_hi"], out["estimate"])

    def test_verdict_four_rules(self):
        def c(est, lo, hi):
            return {"estimate": est, "ci_lo": lo, "ci_hi": hi}

        self.assertEqual(verdict(c(6.0, 1.0, 11.0), c(0.05, -0.1, 0.2)),
                         "fedavg_relevante")
        self.assertEqual(verdict(c(-6.0, -11.0, -1.0), c(-0.05, -0.2, 0.1)),
                         "local_relevante")
        self.assertEqual(verdict(c(1.0, -3.0, 4.9), c(0.05, -0.2, 0.2)),
                         "equivalentes")
        self.assertEqual(verdict(c(6.0, 1.0, 11.0), c(0.3, 0.05, 0.55)),
                         "no_concluyente_o_compromiso")
        self.assertEqual(verdict(c(3.0, -1.0, 8.0), c(0.0, -0.1, 0.1)),
                         "no_concluyente_o_compromiso")
        # borde exacto: Delta cob +5 pp y FA/h sup = +0.25 => FedAvg relevante
        self.assertEqual(verdict(c(DELTA_COV_MIN, 0.01, 9.0),
                                 c(0.1, -0.1, DELTA_FAH_MARGIN)),
                         "fedavg_relevante")
        # Delta cob +5 pp con IC inf <= 0 no es relevante
        self.assertEqual(verdict(c(5.0, 0.0, 9.0), c(0.0, -0.1, 0.1)),
                         "no_concluyente_o_compromiso")


class TestEvalAlignment(unittest.TestCase):
    def test_eval_method_aligns_scores_by_node(self):
        from src.fase1_v47_fl import _eval_method
        # 2 nodos; atacantes a1->0, a2->1; benignos de prueba b1->0, b2->1
        att = pd.DataFrame({
            "client_id": ["a1", "a1", "a2", "a2"],
            "cell": ["flood|L0"] * 2 + ["subscribe|L0"] * 2,
            "is_post": [False, True, False, True],
            "window_start_ms": [0.0, 50.0, 0.0, 50.0],
            "window_end_ms": [50.0, 100.0, 50.0, 100.0],
        })
        test = pd.DataFrame({
            "client_id": ["b1", "b1", "b2", "b2"],
            "window_start_ms": [0.0, 50.0, 0.0, 50.0],
            "window_end_ms": [50.0, 100.0, 50.0, 100.0],
        })
        cal = pd.DataFrame({
            "client_id": ["c1", "c1", "c2", "c2"],
            "window_start_ms": [0.0, 3_600_000.0, 0.0, 3_600_000.0],
            "window_end_ms": [3_600_000.0, 7_200_000.0,
                              3_600_000.0, 7_200_000.0],
        })
        assign = {"attack": {"a1": 0, "a2": 1}, "test": {"b1": 0, "b2": 1},
                  "cal": {"c1": 0, "c2": 1}}
        nodes = {"nodes": {
            0: {"attack_ids": ["a1"], "test_ids": ["b1"], "cal_ids": ["c1"]},
            1: {"attack_ids": ["a2"], "test_ids": ["b2"], "cal_ids": ["c2"]}}}
        hours_test = pd.Series({"b1": 100.0 / 3.6e6, "b2": 100.0 / 3.6e6})
        # nodo 0: cal [0,0], 2 h -> tau = nextafter(0, inf) (1 alarma admitida)
        # nodo 1: cal [5,5], 2 h -> tau = nextafter(5, inf) (> 5, 1 alarma)
        cal_scores = [np.array([0.0, 0.0]), np.array([5.0, 5.0])]
        b_scores = [np.array([1.0, 0.0]), np.array([0.0, 0.0])]
        # nodo 0: post de a1 recibe 0.9 (> tau ~0) ; nodo 1: post de a2 0.1 (< 5)
        a_scores = [np.array([0.0, 0.9]), np.array([0.0, 0.1])]
        cov, fa, tau = _eval_method("local", "p", 42, cal_scores, b_scores,
                                    a_scores, 2, cal, test, att, assign, nodes,
                                    hours_test)
        covd = {r["client_id"]: r["value"] for r in cov}
        self.assertEqual(covd["a1"], 1.0)
        self.assertEqual(covd["a2"], 0.0)
        self.assertEqual(len(cov), 2)   # una fila por cliente (solo post)
        self.assertEqual(len(fa), 2)    # un cliente benigno de prueba por nodo
        self.assertEqual(len(tau), 2)
        self.assertEqual(tau[0]["alarms_supported"], 1)
        self.assertEqual(tau[1]["alarms_supported"], 1)
        self.assertGreater(tau[1]["tau_tie_0p8"], 5.0)
        # scores por nodo alineados: b1 (nodo 0) alarma 1 vez, b2 (nodo 1) 0
        fad = {r["client_id"]: r["value"] for r in fa}
        self.assertGreater(fad["b1"], 0.0)
        self.assertEqual(fad["b2"], 0.0)


class TestLoadData(unittest.TestCase):
    def test_post_windows_match_partition(self):
        from src.fase1_v47_fl import NULL_CELL, PRIMARY_CELLS, load_data
        d = load_data()
        att = d["attack"]
        self.assertEqual(att["client_id"].nunique(), 90)
        self.assertEqual(int(att["is_post"].sum()), 765)
        prim = att[att["is_post"] & (att["cell"] != NULL_CELL)]
        self.assertEqual(int(prim.shape[0]), 682)
        self.assertEqual(int(prim["client_id"].nunique()), 80)
        self.assertEqual(set(att["cell"].unique()), set(PRIMARY_CELLS) | {NULL_CELL})
        self.assertEqual(len(d["test"]), 51072)
        self.assertEqual(len(d["cal"]), 51072)
        self.assertEqual(len(d["train"]), 51072)


class TestPartitionV47(unittest.TestCase):
    def setUp(self):
        self.part = json.loads(PARTITION.read_text(encoding="utf-8"))

    def test_scope_and_counts(self):
        self.assertEqual(self.part["enmienda"], 47)
        self.assertEqual(self.part["attack"]["n_attackers"], 90)
        self.assertEqual(self.part["attack"]["primary_clients"], 80)
        self.assertEqual(self.part["attack"]["post_windows_total"], 765)
        self.assertEqual(self.part["attack"]["pre_windows_total"], 2976)
        self.assertTrue(self.part["overlap_checks"]["all_zero"])
        for key in ("train_cal", "train_test", "cal_test", "train_attack",
                    "cal_attack", "test_attack"):
            self.assertEqual(self.part["overlap_checks"][key], 0)
        # test benigno solo conf42_ben_b: 128 clientes
        self.assertEqual(self.part["test_benign_block"], "conf42_ben_b")
        self.assertEqual(self.part["clients_train"], 128)

    def test_node_totals_and_alarms(self):
        expected = {"noniid_K5": [13, 17, 12, 7, 10],
                    "noniid_K3": [24, 25, 10],
                    "iid_rr_K5": [12, 13, 12, 12, 11]}
        for name, alarms in expected.items():
            p = self.part["partitions"][name]
            got = [v["tau_k_alarms_supported_0p8"] for v in p["nodes"].values()]
            self.assertEqual(got, alarms, name)
            self.assertEqual(sum(v["cal_clients"] for v in p["nodes"].values()), 128)
            self.assertEqual(sum(v["test_clients"] for v in p["nodes"].values()), 128)
            self.assertEqual(sum(v["attack_clients"] for v in p["nodes"].values()), 90)
            self.assertEqual(sum(v["attack_post_windows"] for v in p["nodes"].values()), 765)
            self.assertEqual(sum(v["primary_clients"] for v in p["nodes"].values()), 80)
            self.assertEqual(sum(v["primary_post_windows"] for v in p["nodes"].values()), 682)
            self.assertEqual(sum(v["primary_post_labeled"] for v in p["nodes"].values()), 659)
            self.assertNotIn("kruskal_p", json.dumps(p["heterogeneity_eta2"]))

    def test_eta2_has_no_pvalues(self):
        for name, p in self.part["partitions"].items():
            for c, v in p["heterogeneity_eta2"].items():
                self.assertEqual(set(v.keys()), {"eta2"})
                self.assertGreaterEqual(v["eta2"], 0.0)
                self.assertLessEqual(v["eta2"], 1.0)
        # el control IID round-robin no muestra heterogeneidad marcada
        iid = self.part["partitions"]["iid_rr_K5"]["heterogeneity_eta2"]
        for c in ("publish_rate", "payload_len_mean", "topic_entropy"):
            self.assertLessEqual(iid[c]["eta2"], 0.063)

    def test_eta2_pure(self):
        g = [np.array([1.0, 2.0]), np.array([5.0, 6.0])]
        self.assertAlmostEqual(eta2(g), 16.0 / 17.0)

    def test_ae12_param_count(self):
        import os
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        from src.fase1_v47_fl import build_ae12
        self.assertEqual(build_ae12().count_params(), 2164)


if __name__ == "__main__":
    unittest.main()
