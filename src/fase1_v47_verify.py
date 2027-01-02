"""Enmienda 47 (Tarea 3): verificacion de `attack_conf47` y criba <=1 %.

1. Recuperacion/paridad: recomputa desde tap_events.jsonl y planes frente al
   resumen de captura.
2. topic_len_mean = 14 y topic_depth_mean = 3 en TODAS las ventanas y sobres.
3. Cadencias: SUBSCRIBE (L0 50, L1 25, L2 16 post por atacante; QoS 0; un
   destino ajeno fijo que sustituye a la suscripcion autorizada) y rafagas de
   flood L2 (8 grupos x 5 cada 50 publishes post, 2 ms, mismo topico).
4. Criba: AE12 centralizado entrenado en conf42_ben_a (escalador propio),
   tau tie-aware 0.8 FA/h en conf42_ben_c, semillas 42-51; puntua SOLO
   ventanas benignas: base c47b* completos y tramos pre-cambio de atacantes.
   NO puntua ventanas posteriores al cambio ni de ataque.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import pandas as pd

from .fase1_pilot import tap_to_envelopes
from .fase1_tau_protocol import exposure_hours, threshold_at_fa_per_hour
from .fase1_v2_capture import _align_flags
from .fase1_v44_features import BLOCKS
from .fase1_v47_capture import (BLOCK, DEFAULT_OUT, N_BASE, SEED, build_profiles,
                                plan_for)
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = DEFAULT_OUT / BLOCK
SEEDS = tuple(range(42, 52))
F = list(FEATURE_NAMES)


def main() -> None:
    profiles = build_profiles()
    plans = {p["client_id"]: plan_for(p) for p in profiles}
    meta = {p["client_id"]: p for p in profiles}
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    w = pd.read_csv(OUT / "windows_stride50.csv")
    w["client_id"] = w["client_id"].astype(str)
    events = [json.loads(l) for l in
              (OUT / "tap_events.jsonl").read_text(encoding="utf-8").splitlines()
              if l.strip()]
    envelopes = tap_to_envelopes(events)

    ver: dict = {"enmienda": 47, "task": 3, "block": BLOCK, "seed": SEED,
                 "checks": {}, "criba": {}}
    ok = True

    # ---------- 1. recuperacion / paridad desde tap ----------
    tap_pubs = [e for e in events if e["packet_type"] == "PUBLISH"]
    tap_subs = []
    for e in events:
        if e["packet_type"] == "SUBSCRIBE":
            for t, q in e.get("topics", []):
                tap_subs.append((e.get("client_id"), t, int(q)))
    exp_pub = Counter()
    exp_sub = Counter()
    for cid, plan in plans.items():
        for ev in plan:
            if ev["kind"] == "publish":
                exp_pub[(cid, ev["topic"], int(ev["qos"]), int(ev["retain"]),
                         int(ev["payload_len"]))] += 1
            else:
                exp_sub[(cid, ev["topic"], int(ev["qos"]))] += 1
    tp = Counter((e["client_id"], e["topic"], int(e["qos"]), int(e["retain"]),
                  int(e["payload_len"])) for e in tap_pubs)
    ts = Counter(tap_subs)
    rec_pub = sum((exp_pub & tp).values()) / sum(exp_pub.values())
    rec_sub = sum((exp_sub & ts).values()) / sum(exp_sub.values())
    per_client_mism = 0
    by_client_env: dict[str, list[dict]] = {}
    for env in envelopes:
        by_client_env.setdefault(env["source_client"], []).append(env)
    for cid, envs in by_client_env.items():
        envs.sort(key=lambda e: e["ts"])
        _, mm = _align_flags(envs, plans.get(cid, []))
        per_client_mism += mm
    ver["checks"]["recovery"] = {
        "expected_publishes": int(sum(exp_pub.values())),
        "captured_publishes": int(len(tap_pubs)),
        "matched_publishes": int(sum((exp_pub & tp).values())),
        "publish_recovery_frac": float(rec_pub),
        "expected_subscribes": int(sum(exp_sub.values())),
        "captured_subscribes": int(len(tap_subs)),
        "matched_subscribes": int(sum((exp_sub & ts).values())),
        "subscribe_recovery_frac": float(rec_sub),
        "alignment_mismatches_recomputed": int(per_client_mism),
        "alignment_mismatches_summary": int(summary["alignment_mismatches"]),
        "feature_parity_max_abs_diff": float(summary["feature_parity_max_abs_diff"]),
        "worker_errors": summary["worker_errors"],
        "tap_errors": summary["tap_errors"],
        "capture_ok": bool(summary["capture_ok"]),
    }
    c1 = (rec_pub >= 0.999 and rec_sub >= 0.99 and per_client_mism == 0
          and summary["feature_parity_max_abs_diff"] <= 1e-9
          and not summary["worker_errors"] and not summary["tap_errors"]
          and summary["capture_ok"])
    ver["checks"]["recovery"]["pass"] = bool(c1)
    ok &= c1

    # ---------- 2. topicos 14 B / profundidad 3 ----------
    lens_raw = [len(e["topic"].encode("utf-8")) for e in envelopes]
    dep_raw = [1 + e["topic"].count("/") for e in envelopes]
    tl_viol = int((np.abs(w["topic_len_mean"].to_numpy(float) - 14.0) > 1e-9).sum())
    td_viol = int((np.abs(w["topic_depth_mean"].to_numpy(float) - 3.0) > 1e-9).sum())
    ver["checks"]["topics"] = {
        "raw_envelopes": len(envelopes),
        "raw_len_min": int(min(lens_raw)), "raw_len_max": int(max(lens_raw)),
        "raw_depth_min": int(min(dep_raw)), "raw_depth_max": int(max(dep_raw)),
        "raw_all_len14_depth3": bool(all(x == 14 for x in lens_raw)
                                     and all(x == 3 for x in dep_raw)),
        "windows": int(len(w)),
        "windows_len_ne_14": tl_viol, "windows_depth_ne_3": td_viol,
        "window_topic_len_values": sorted(set(np.round(w["topic_len_mean"], 6)))[:5],
        "window_topic_depth_values": sorted(set(np.round(w["topic_depth_mean"], 6)))[:5],
    }
    c2 = (all(x == 14 for x in lens_raw) and all(x == 3 for x in dep_raw)
          and tl_viol == 0 and td_viol == 0)
    ver["checks"]["topics"]["pass"] = bool(c2)
    ok &= c2

    # ---------- 3. cadencias y planes ----------
    cadence = {"L0": (8, 50), "L1": (16, 25), "L2": (25, 16)}
    cad = {"subscribe": {}, "flood_L2_bursts": {}, "cells": {}}
    sub_ok = True
    for cid, p in meta.items():
        if p.get("role") != "attack":
            continue
        plan = plans[cid]
        subs_cap = [(t, q) for c, t, q in tap_subs if c == cid]
        subs_plan = [(ev["topic"], int(ev["qos"])) for ev in plan if ev["kind"] == "subscribe"]
        if Counter(subs_cap) != Counter(subs_plan):
            sub_ok = False
        if p["family"] == "subscribe":
            cad_n, n_post = cadence[p["variant"]]
            post_targets = {ev["topic"] for ev in plan if ev["kind"] == "subscribe"
                            and ev["is_attack"]}
            post_qos = {int(ev["qos"]) for ev in plan if ev["kind"] == "subscribe"
                        and ev["is_attack"]}
            n_post_att = sum(1 for ev in plan if ev["kind"] == "subscribe" and ev["is_attack"])
            # pre: suscripciones autorizadas a topicos propios, QoS 0
            pre_subs = [ev for ev in plan if ev["kind"] == "subscribe" and not ev["is_attack"]]
            pre_own = all(ev["topic"].startswith(f"lab/{cid}/") for ev in pre_subs)
            key = p["variant"]
            e = cad["subscribe"].setdefault(key, {"attackers": 0, "post_subs_list": [],
                                                 "targets_ok": 0, "qos0_ok": 0,
                                                 "single_target_ok": 0})
            e["attackers"] += 1
            e["post_subs_list"].append(n_post_att)
            e["targets_ok"] += int(post_targets == {p["foreign_target"]})
            e["qos0_ok"] += int(post_qos == {0})
            e["single_target_ok"] += int(len(post_targets) == 1 and pre_own)
            sub_ok &= (n_post_att == n_post and post_targets == {p["foreign_target"]}
                       and post_qos == {0} and pre_own)
        if p["family"] == "flood" and p["variant"] == "L2":
            # rafagas: 5 eventos is_attack consecutivos tras cada 50 publishes post
            pre = int(p["pre_publishes"])
            f_idx = pre + (pre - 1) // 25
            post = plan[f_idx:]
            post_seen = 0
            att_groups = []
            i = 0
            while i < len(post):
                ev = post[i]
                if ev["kind"] == "publish" and not ev["is_attack"]:
                    post_seen += 1
                    i += 1
                elif ev["kind"] == "publish" and ev["is_attack"]:
                    g = []
                    while (i < len(post) and post[i]["kind"] == "publish"
                           and post[i]["is_attack"]):
                        g.append(post[i]); i += 1
                    att_groups.append((post_seen, len(g),
                                       {round(x["delay_ms"], 3) for x in g},
                                       len({x["topic"] for x in g})))
                else:
                    i += 1
            e = cad["flood_L2_bursts"].setdefault("rows", [])
            e.append({"client": cid, "groups": len(att_groups),
                      "sizes": sorted({g[1] for g in att_groups}),
                      "every50": all(g[0] % 50 == 0 for g in att_groups if g[0] > 0),
                      "positions": sorted({g[0] for g in att_groups}),
                      "delays": sorted({d for g in att_groups for d in g[2]}),
                      "single_topic_per_group": all(g[3] == 1 for g in att_groups)})
    # resumen cadencias
    for v, e in cad["subscribe"].items():
        lst = e["post_subs_list"]
        cad["subscribe"][v] = {"attackers": e["attackers"],
                               "post_subs_min": min(lst), "post_subs_max": max(lst),
                               "post_subs_expected": cadence[v][1],
                               "targets_ok": e["targets_ok"], "qos0_ok": e["qos0_ok"],
                               "single_target_and_pre_own_ok": e["single_target_ok"]}
        sub_ok &= (min(lst) == max(lst) == cadence[v][1] and e["targets_ok"] == e["attackers"]
                   and e["qos0_ok"] == e["attackers"]
                   and e["single_target_ok"] == e["attackers"])
    rows = cad["flood_L2_bursts"].pop("rows", [])
    cad["flood_L2_bursts"] = {
        "attackers_checked": len(rows),
        "all_groups_8": all(r["groups"] == 8 for r in rows),
        "all_sizes_5": all(r["sizes"] == [5] for r in rows),
        "all_every50": all(r["every50"] for r in rows),
        "all_single_topic": all(r["single_topic_per_group"] for r in rows),
        "all_delay_2ms": all(r["delays"] == [2.0] for r in rows),
        "example": rows[0] if rows else None,
    }
    burst_ok = (len(rows) == 10 and cad["flood_L2_bursts"]["all_groups_8"]
                and cad["flood_L2_bursts"]["all_sizes_5"]
                and cad["flood_L2_bursts"]["all_every50"]
                and cad["flood_L2_bursts"]["all_single_topic"]
                and cad["flood_L2_bursts"]["all_delay_2ms"])
    # resumen por celda de parametros realizados del plan post
    cells = {}
    for p in profiles:
        if p.get("role") != "attack":
            continue
        cid = p["client_id"]
        pre = int(p["pre_publishes"])
        f_idx = pre + (pre - 1) // 25  # primer evento de la fase post
        plan = plans[cid]
        post = plan[f_idx:]
        attacked = [ev for ev in post if ev["is_attack"]]
        cell_key = f"{p['family']}|{p['variant']}"
        c = cells.setdefault(cell_key, {
            "attackers": 0, "post_events": 0, "post_publishes": 0,
            "attack_events": 0, "post_subscribes": 0, "qos_mean_attack": [],
            "retain_mean_attack": [], "payload_mean_attack": [],
            "topic_len_attack": set(), "topic_depth_attack": set(),
            "distinct_topics_attack": []})
        c["attackers"] += 1
        c["post_events"] += len(post)
        c["post_publishes"] += sum(1 for ev in post if ev["kind"] == "publish")
        c["attack_events"] += len(attacked)
        c["post_subscribes"] += sum(1 for ev in post if ev["kind"] == "subscribe")
        if attacked:
            c["qos_mean_attack"].append(float(np.mean([ev["qos"] for ev in attacked])))
            c["retain_mean_attack"].append(float(np.mean([ev["retain"] for ev in attacked])))
            c["payload_mean_attack"].append(float(np.mean([ev["payload_len"] for ev in attacked])))
            c["topic_len_attack"].update(len(ev["topic"]) for ev in attacked)
            c["topic_depth_attack"].update(1 + ev["topic"].count("/") for ev in attacked)
            c["distinct_topics_attack"].append(len({ev["topic"] for ev in attacked}))
    for k, c in cells.items():
        c["mean_qos_attack"] = float(np.mean(c["qos_mean_attack"]))
        c["mean_retain_attack"] = float(np.mean(c["retain_mean_attack"]))
        c["mean_payload_attack"] = float(np.mean(c["payload_mean_attack"]))
        c["topic_len_attack"] = sorted(c["topic_len_attack"])
        c["topic_depth_attack"] = sorted(c["topic_depth_attack"])
        c["mean_distinct_topics_attack"] = float(np.mean(c["distinct_topics_attack"]))
        for kk in ("qos_mean_attack", "retain_mean_attack",
                   "payload_mean_attack", "distinct_topics_attack"):
            del c[kk]
    ver["checks"]["cadence"] = {"subscribe": cad["subscribe"],
                                "flood_L2_bursts": cad["flood_L2_bursts"],
                                "captured_subs_equal_plan": bool(sub_ok),
                                "cells_realized": cells}
    ver["checks"]["cadence"]["pass"] = bool(sub_ok and burst_ok)
    ok &= (sub_ok and burst_ok)

    # ---------- 4. criba <=1 % (solo ventanas benignas pre-cambio) ----------
    w = w.sort_values(["client_id", "window_start_ms"]).reset_index(drop=True)
    w["window_index"] = w.groupby("client_id").cumcount()
    w["f_idx"] = [int(meta[c]["pre_publishes"]) + (int(meta[c]["pre_publishes"]) - 1) // 25
                  if meta[c].get("role") == "attack" else -1 for c in w["client_id"]]
    w["pre_nwin"] = np.where(w["role"] == "attack", (w["f_idx"] // 50).astype(int), -1)
    benign_mask = ((w["role"] == "benign_base")
                   | ((w["role"] == "attack") & (w["window_index"] < w["pre_nwin"])))
    score_df = w[benign_mask].reset_index(drop=True)
    churn_widx = {}
    for p in profiles:
        if p.get("role") != "benign_base":
            continue
        cid = p["client_id"]
        pl = plans[cid]
        j = next((i for i, ev in enumerate(pl) if "/d" in ev["topic"]), -1)
        churn_widx[cid] = j // 50 if j >= 0 else -1
    score_df["is_churn_win"] = [
        (churn_widx.get(c, -2) == int(wi)) if r == "benign_base" else False
        for c, wi, r in zip(score_df["client_id"], score_df["window_index"], score_df["role"])]
    attack_labeled = int((w["label"] == 1).sum())
    post_rows = int((~benign_mask).sum())
    assert (score_df["label"] == 0).all(), "ventana de ataque en el conjunto de criba"
    ver["criba"]["windows_total"] = int(len(w))
    ver["criba"]["windows_attack_labeled_not_scored"] = attack_labeled
    ver["criba"]["windows_post_not_scored"] = post_rows
    ver["criba"]["windows_scored_benign"] = int(len(score_df))
    ver["criba"]["scored_by_part"] = {
        "base": int((score_df["role"] == "benign_base").sum()),
        "attacker_pre": int((score_df["role"] == "attack").sum()),
    }
    ver["criba"]["scored_clients"] = {
        "base": int(score_df.loc[score_df["role"] == "benign_base", "client_id"].nunique()),
        "attacker_pre": int(score_df.loc[score_df["role"] == "attack", "client_id"].nunique()),
    }

    def load(b):
        cap, sub, _ = BLOCKS[b]
        return pd.read_csv(ROOT / "out" / cap / sub / "windows_stride50.csv")

    tr, cal, pt = load("conf42_ben_a"), load("conf42_ben_c"), load("conf42_ben_b")
    Xtr = tr[F].to_numpy(float)
    mean = Xtr.mean(axis=0)
    std = Xtr.std(axis=0)
    const = std < 1e-12
    scale = np.where(const, 1.0, std)
    Ztr = (Xtr - mean) / scale
    Zcal = (cal[F].to_numpy(float) - mean) / scale
    Zpt = (pt[F].to_numpy(float) - mean) / scale
    hours_cal = float(exposure_hours(cal))
    Zscore = (score_df[F].to_numpy(float) - mean) / scale
    part_base = (score_df["role"] == "benign_base").to_numpy()
    part_att = ~part_base
    ver["criba"].update({"train_block": "conf42_ben_a", "train_windows": int(len(tr)),
                         "cal_block": "conf42_ben_c", "cal_windows": int(len(cal)),
                         "cal_hours": hours_cal, "probe_block": "conf42_ben_b",
                         "probe_windows": int(len(pt)),
                         "constant_features": [F[i] for i in range(len(F)) if const[i]],
                         "seeds": list(SEEDS), "epochs": 20, "batch": 1024,
                         "lr": 1e-3, "alarm": "score >= tau",
                         "tau_target_fa_per_hour": 0.8, "per_seed": {}})
    passes = []
    for seed in SEEDS:
        keras.utils.set_random_seed(seed)
        inp = keras.Input(shape=(len(F),))
        x = keras.layers.Dense(32, activation="relu")(inp)
        x = keras.layers.Dense(16, activation="relu")(x)
        x = keras.layers.Dense(8, activation="relu")(x)
        x = keras.layers.Dense(16, activation="relu")(x)
        x = keras.layers.Dense(32, activation="relu")(x)
        out = keras.layers.Dense(len(F), activation="linear")(x)
        model = keras.Model(inp, out)
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
        model.fit(Ztr, Ztr, epochs=20, batch_size=1024, verbose=0, shuffle=True)

        def sc(Z):
            rec = model.predict(Z, batch_size=4096, verbose=0)
            return np.mean((Z - rec) ** 2, axis=1)

        s_cal = sc(Zcal)
        tau = float(threshold_at_fa_per_hour(s_cal, hours_cal, 0.8))
        fa_cal = int(np.sum(s_cal >= tau))
        s = sc(Zscore)
        over = s >= tau
        churn_mask = score_df["is_churn_win"].to_numpy()
        res = {
            "tau": tau, "fa_cal": fa_cal,
            "fa_per_hour_cal": float(fa_cal / hours_cal),
            "benign_over_tau": int(over.sum()), "benign_windows": int(len(over)),
            "benign_frac_over_tau": float(over.mean()),
            "attacker_pre_over": int(over[part_att].sum()),
            "attacker_pre_frac": float(over[part_att].mean()),
            "base_over": int(over[part_base].sum()),
            "base_windows": int(part_base.sum()),
            "base_frac": float(over[part_base].mean()),
            "base_over_tau_churn_transition": int(over[part_base & churn_mask].sum()),
            "base_churn_transition_windows": int((part_base & churn_mask).sum()),
            "base_over_tau_non_churn": int(over[part_base & ~churn_mask].sum()),
            "base_non_churn_frac": float(
                over[part_base & ~churn_mask].sum() / max(1, (part_base & ~churn_mask).sum())),
            "probe_conf42_ben_b_frac": float(np.mean(sc(Zpt) >= tau)),
        }
        # Criterio registrado (Enmienda 47): <=1 % de las ventanas benignas
        # del bloque (base + tramos pre de atacantes) en cada semilla.
        res["le_1pct"] = bool(res["benign_frac_over_tau"] <= 0.01)
        res["base_only_le_1pct"] = bool(res["base_frac"] <= 0.01)
        passes.append(res["le_1pct"])
        ver["criba"]["per_seed"][str(seed)] = res
        print(f"[seed {seed}] tau={tau:.6g} fa_cal={fa_cal} benigno bloque: "
              f"{res['benign_frac_over_tau']:.4%} ({res['benign_over_tau']}/{res['benign_windows']}) "
              f"pre-atacantes {res['attacker_pre_frac']:.4%} base {res['base_frac']:.4%} "
              f"(churn {res['base_over_tau_churn_transition']}/{res['base_churn_transition_windows']}, "
              f"no-churn {res['base_over_tau_non_churn']}) "
              f"conf42_b {res['probe_conf42_ben_b_frac']:.4%} le_1pct={res['le_1pct']}",
              flush=True)
        del model
    ver["criba"]["criterion_le_1pct_all_seeds"] = bool(all(passes))
    ver["criba"]["criterion_scope"] = ("<=1 % de ventanas benignas del bloque "
                                       "(base + tramos pre de atacantes) por semilla")
    ver["criba"]["base_only_le_1pct_all_seeds"] = bool(
        all(v["base_only_le_1pct"] for v in ver["criba"]["per_seed"].values()))
    ver["criba"]["seeds_failing"] = [str(s) for s, p in zip(SEEDS, passes) if not p]
    ok &= bool(all(passes))
    ver["overall_pass"] = bool(ok)
    ver["stop_before_attack_scoring"] = True
    (OUT / "verify.json").write_text(json.dumps(ver, indent=2, ensure_ascii=False, default=str),
                                     encoding="utf-8")
    print("recovery:", {k: ver["checks"]["recovery"][k] for k in
                        ("publish_recovery_frac", "subscribe_recovery_frac",
                         "alignment_mismatches_recomputed", "feature_parity_max_abs_diff")})
    print("topics:", ver["checks"]["topics"])
    print("cadence:", json.dumps(ver["checks"]["cadence"]["subscribe"]),
          "| bursts:", ver["checks"]["cadence"]["flood_L2_bursts"])
    print("overall_pass:", ver["overall_pass"], "| criba_all:", ver["criba"]["criterion_le_1pct_all_seeds"])


if __name__ == "__main__":
    main()
