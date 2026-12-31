"""Auditoria exploratoria L2 (Enmienda 29): localizar detecciones y medir lambda.

No reentrena, no recalibra y no modifica umbrales. Responde dos preguntas:
1) donde caen las ~1% de detecciones L2 de `vae_elbo_b03` en `attack_val5`;
2) cuanto cambian los topics en trafico benigno (lambda) y si la novedad de
   topics es un atajo del generador o una senal defendible.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .fase1_tau_protocol import exposure_hours
from .fase1_v2_capture import DEFAULT_OUT
from .fase1_v31_eval import (ATTACK_DIR, FREEZE_OUT, METHODS, TARGET,
                             TRAIN_OUT, load_freeze_thresholds,
                             load_maxz_thresholds, scores_for_seed)
from .fase1_v3_data import read_block_windows
from .fase1_v3_eval import load_models, load_scalers
from .fase1_v3_models import SEEDS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v3_l2_audit"
BLOCKS = ("cal_near", "cal_shift", "val5_near", "val5_shift")


def _load_events(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _topic_audit_events(events: list[dict], split_at: int | None = None) -> dict[str, Any]:
    """Mide cambios de topic por cliente sobre eventos PUBLISH c2b."""
    by_client: dict[str, list[str]] = {}
    for e in events:
        if e.get("packet_type") != "PUBLISH" or e.get("direction") != "c2b":
            continue
        by_client.setdefault(str(e["client_id"]), []).append(str(e.get("topic", "")))
    rows = []
    for cid, topics in sorted(by_client.items()):
        n = len(topics)
        warm = min(50, n)
        warm_topics = set(topics[:warm])
        seen = set(warm_topics)
        novel_pubs = 0
        novel_topics = set()
        first_novel = None
        switches = 0
        for i, t in enumerate(topics):
            if i >= warm and t not in warm_topics:
                novel_pubs += 1
                if t not in novel_topics and first_novel is None:
                    first_novel = i
                novel_topics.add(t)
            if i >= warm and t not in seen:
                seen.add(t)
            if i and t != topics[i - 1]:
                switches += 1
        # ventanas no solapadas de 50 publishes: alguna publicacion novel?
        win_novel = 0
        n_win = n // 50
        seen_w = set(topics[:50])
        for w in range(1, n_win):
            seg = topics[w * 50:(w + 1) * 50]
            if any(t not in seen_w for t in seg):
                win_novel += 1
            seen_w.update(seg)
        row = {
            "client_id": cid, "n_pubs": n, "n_topics_total": len(set(topics)),
            "novel_pubs_post_warmup": novel_pubs,
            "novel_topic_count_post_warmup": len(novel_topics),
            "first_novel_publish_index": first_novel,
            "topic_switch_rate": switches / max(1, n - 1),
            "windows_with_novel_topic": win_novel,
            "n_windows": n_win,
        }
        if split_at is not None:
            pre = topics[:split_at]
            post = topics[split_at:]
            pre_set = set(pre)
            new_in_post = {t for t in post if t not in pre_set}
            row.update({
                "pre_n_pubs": len(pre), "post_n_pubs": len(post),
                "pre_n_topics": len(set(pre)),
                "post_n_topics": len(set(post)),
                "new_topics_in_post": len(new_in_post),
                "post_pubs_on_new_topics_frac": (
                    sum(1 for t in post if t in new_in_post) / max(1, len(post))),
            })
        rows.append(row)
    return {"n_clients": len(rows), "rows": rows}


def _summarize_topic_audit(audit: dict[str, Any], split: bool = False) -> dict[str, Any]:
    rows = audit["rows"]
    if not rows:
        return {"n_clients": 0}
    df = pd.DataFrame(rows)
    out = {
        "n_clients": int(len(df)),
        "pubs_total": int(df["n_pubs"].sum()),
        "mean_topics_total": float(df["n_topics_total"].mean()),
        "min_topics_total": int(df["n_topics_total"].min()),
        "max_topics_total": int(df["n_topics_total"].max()),
        "clients_with_novel_after_warmup": int((df["novel_pubs_post_warmup"] > 0).sum()),
        "novel_pubs_post_warmup_total": int(df["novel_pubs_post_warmup"].sum()),
        "post_warmup_pubs_total": int((df["n_pubs"] - 50).clip(lower=0).sum()),
        "novel_pubs_post_warmup_frac": float(
            df["novel_pubs_post_warmup"].sum()
            / max(1, (df["n_pubs"] - 50).clip(lower=0).sum())),
        "windows_with_novel_topic": int(df["windows_with_novel_topic"].sum()),
        "windows_total": int(df["n_windows"].sum()),
        "topic_switch_rate_mean": float(df["topic_switch_rate"].mean()),
    }
    if split and "post_pubs_on_new_topics_frac" in df:
        out.update({
            "pre_n_topics_mean": float(df["pre_n_topics"].mean()),
            "post_n_topics_mean": float(df["post_n_topics"].mean()),
            "new_topics_in_post_mean": float(df["new_topics_in_post"].mean()),
            "post_pubs_on_new_topics_frac_mean": float(
                df["post_pubs_on_new_topics_frac"].mean()),
        })
    return out


def _pi3_stats(df: pd.DataFrame) -> dict[str, Any]:
    n = len(df)
    dt = df["distinct_topics"]
    ent = df["topic_entropy"]
    return {
        "n_windows": int(n),
        "distinct_topics_mean": float(dt.mean()),
        "distinct_topics_max": float(dt.max()),
        "pi3_ge3": float((dt >= 3).mean()),
        "pi3_ge3_entropy_ge15": float(((dt >= 3) & (ent >= 1.5)).mean()),
        "frac_ge4": float((dt >= 4).mean()),
    }


def run(out_dir: Path = OUT, train_out: Path = TRAIN_OUT,
        freeze_out: Path = FREEZE_OUT, data_root: Path = DEFAULT_OUT,
        attack_dir: Path = ATTACK_DIR, seeds=SEEDS) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scalers = load_scalers(train_out)
    models = load_models(train_out, seeds=seeds)
    thr = load_freeze_thresholds(freeze_out / "tau_selected_per_seed.csv", seeds=seeds)
    thr.update(load_maxz_thresholds(train_out / "tau_thresholds_per_seed.csv", seeds=seeds))

    attack_df = pd.read_csv(Path(attack_dir) / "windows_stride50.csv")
    y = attack_df["label"].to_numpy() == 1
    kind = attack_df["final_kind"].astype(str).to_numpy()
    l2_mask = y & (kind == "compromise_L2")
    dt = attack_df["distinct_topics"].to_numpy(float)
    l2_df = attack_df.loc[l2_mask].copy()
    l2_idx = np.flatnonzero(l2_mask)

    # 1) Detecciones L2 por semilla/metodo y localizacion
    det_rows = []
    client_rows = []
    for seed in seeds:
        scores = scores_for_seed(models[int(seed)]["vae"], scalers, attack_df)
        for method in ("vae_elbo_b03", "max_abs_z_12"):
            threshold = thr[(method, "near", int(seed))]
            det = scores[method] >= threshold
            l2_det = det[l2_mask]
            # ventanas L2 detectadas y su distinct_topics
            for pos, idx in enumerate(l2_idx):
                det_rows.append({
                    "method": method, "seed": int(seed),
                    "client_id": str(attack_df.iloc[idx]["client_id"]),
                    "window_start_ms": int(attack_df.iloc[idx]["window_start_ms"]),
                    "score": float(scores[method][idx]),
                    "threshold": float(threshold),
                    "detected": bool(l2_det[pos]),
                    "distinct_topics": float(dt[idx]),
                    "topic_entropy": float(attack_df.iloc[idx]["topic_entropy"]),
                    "is_ge4": bool(dt[idx] >= 4),
                })
            # metrica por cliente: detectado en las 10 primeras ventanas de ataque
            l2_clients = l2_df["client_id"].astype(str).to_numpy()
            # ordenar por client_id y ventana
            order = np.lexsort((l2_df["window_start_ms"].to_numpy(),
                                l2_clients))
            det_ord = l2_det[order]
            cli_ord = l2_clients[order]
            for cid in sorted(set(cli_ord)):
                mask_c = cli_ord == cid
                seq = det_ord[mask_c]
                first10 = seq[:10]
                hits = np.flatnonzero(seq)
                client_rows.append({
                    "method": method, "seed": int(seed), "client_id": cid,
                    "n_attack_windows": int(mask_c.sum()),
                    "detected_any": bool(seq.any()),
                    "detected_first10": bool(first10.any()),
                    "first_detection_offset": int(hits[0]) if len(hits) else -1,
                    "detections_total": int(seq.sum()),
                })

    det_df = pd.DataFrame(det_rows)
    det_df.to_csv(out_dir / "l2_detections_by_seed.csv", index=False)
    client_df = pd.DataFrame(client_rows)
    client_df.to_csv(out_dir / "l2_client_detections.csv", index=False)

    detection_summary = {}
    for method in ("vae_elbo_b03", "max_abs_z_12"):
        sub = det_df[det_df["method"] == method]
        cli = client_df[client_df["method"] == method]
        per_seed = {}
        for seed in seeds:
            s = sub[sub["seed"] == int(seed)]
            c = cli[cli["seed"] == int(seed)]
            hit = s[s["detected"]]
            per_seed[int(seed)] = {
                "detected_L2_windows": int(len(hit)),
                "n_L2_windows": int(len(s)),
                "recall_L2": float(len(hit) / max(1, len(s))),
                "detected_ge4": int(hit["is_ge4"].sum()),
                "detected_dt_eq3": int((~hit["is_ge4"]).sum()),
                "clients_detected_any": int(c["detected_any"].sum()),
                "clients_detected_first10": int(c["detected_first10"].sum()),
                "n_clients": int(len(c)),
                "detected_window_dt_values": sorted(set(hit["distinct_topics"].tolist())),
            }
        detection_summary[method] = per_seed

    # 2) lambda en benigno y ataque
    topic_out = {}
    for block in BLOCKS:
        ev = _load_events(Path(data_root) / block / "tap_events.jsonl")
        audit = _topic_audit_events(ev)
        topic_out[block] = _summarize_topic_audit(audit)
        df = read_block_windows(block, data_root)
        topic_out[block]["pi3"] = _pi3_stats(df)
    ev = _load_events(Path(attack_dir) / "tap_events.jsonl")
    audit = _topic_audit_events(ev, split_at=1200)
    # separar benignos/L2/L1 por prefijo de cliente del manifiesto
    man = json.loads((Path(attack_dir) / "manifest.json").read_text(encoding="utf-8"))
    meta = {p["client_id"]: p for p in man["profiles"]}
    groups = {"benign": [], "compromise_L2": [], "compromise_L1_sub": []}
    for row in audit["rows"]:
        k = meta.get(row["client_id"], {}).get("final_kind", "benign")
        groups.setdefault(k, []).append(row)
    for k, rows in groups.items():
        topic_out[f"attack_val5_{k}"] = _summarize_topic_audit(
            {"n_clients": len(rows), "rows": rows}, split=(k != "benign"))
        if k == "compromise_L2":
            # primera ventana de ataque: distinct_topics y topics
            sub = attack_df[attack_df["final_kind"] == k]
            atk = sub[sub["label"] == 1]
            topic_out[f"attack_val5_{k}"]["attack_first_window_dt_mean"] = float(
                atk.groupby("client_id")["distinct_topics"].first().mean())
            topic_out[f"attack_val5_{k}"]["attack_dt_ge4_frac"] = float(
                (atk["distinct_topics"] >= 4).mean())

    # 3) pi3 de bloques benignos de attack_val5 (ventanas label=0, final_kind=benign)
    ben = attack_df[attack_df["final_kind"] == "benign"]
    topic_out["attack_val5_benign"]["pi3"] = _pi3_stats(ben)

    meta_out = {
        "plan": "fase1_v3_l2_audit",
        "enmienda": 29,
        "scope": "exploratorio; no reentrena ni recalibra; val5/attack_val5 quemados",
        "threshold_target_fa_per_hour": TARGET,
        "methods": list(("vae_elbo_b03", "max_abs_z_12")),
        "l2_detection_summary": detection_summary,
        "topic_audit": topic_out,
        "notes": [
            "lambda benigno se mide como publishes sobre topics nuevos despues de las primeras 50 publicaciones por cliente",
            "las capturas benignas v2 usan un conjunto fijo de topics por cliente; lambda mide el generador, no MQTT real",
            "pi3 se mide sobre distinct_topics >= 3 (soporte de L2 con 3 topics)",
        ],
    }
    (out_dir / "l2_audit_summary.json").write_text(
        json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[l2-audit] escrito en {out_dir}", flush=True)
    return meta_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Auditoria exploratoria L2")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--train-out", type=Path, default=TRAIN_OUT)
    ap.add_argument("--freeze-out", type=Path, default=FREEZE_OUT)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--attack-dir", type=Path, default=ATTACK_DIR)
    args = ap.parse_args()
    run(out_dir=args.out_dir, train_out=args.train_out,
        freeze_out=args.freeze_out, data_root=args.data_root,
        attack_dir=args.attack_dir)


if __name__ == "__main__":
    main()
