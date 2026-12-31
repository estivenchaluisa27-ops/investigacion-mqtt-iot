"""Fase 1 v2: captura real con suscripciones benignas y test escalonado.

Corrige el atajo del banco v1 (`subscribe_rate == 0` en todos los benignos):
- Particiones benignas (`train`, `val`, `cal_near`, `cal_shift`, `test`):
  cada cliente benigno emite SUBSCRIBE a su propio topic cada 25 publishes
  (autorizado por ACL), con topic/QoS propios del cliente.
- `final_test` (diseno congelado antes de capturar, no usado en desarrollo):
  64 dispositivos `ftNNN` x 2450 publishes base; 32 permanecen benignos todo
  el tiempo; 32 pasan de benignos a comprometidos tras 1200 publishes:
    * 16 `compromise_L2`: copian topic/longitud/QoS/ritmo benigno pero rotan
      a 4 topics `lab/<cid>/c{k}` (compromiso sutil).
    * 16 `compromise_L1_sub`: perfil comprometido mas visible (rate 55-85 ms,
      payload 18-32 B, QoS 0.5, retain 0.2) + SUBSCRIBE no autorizado cada 25
      publishes a `lab/ft000/t0` (misma longitud/depth que topic benigno).

Captura por tap TCP pasivo 127.0.0.1:1884 -> Mosquitto dedicado 127.0.0.1:11884,
ACL/passwd efimeros. Sin payload persistido; sin tocar 1883.
"""
from __future__ import annotations

import argparse
import json
import random
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

import pandas as pd

try:
    import paho.mqtt.client as mqtt
except ImportError:  # pragma: no cover
    mqtt = None  # type: ignore[assignment]

from .features import FEATURE_NAMES, SlidingWindowFeatures, compute_features, parse_envelope
from .fase1_pilot import (HOST, LISTEN_PORT, BACKEND_PORT, MOSQUITTO_EXE,
                          WaitClient, make_passwd, stratum_of, tap_to_envelopes,
                          wait_port)
from .fase1_real_capture import (PARTITION_GROUP, PARTITION_PREFIX,
                                 PARTITION_SEED_OFFSET, partition_profile)
from .fase1_real_ood import broker_config_real, client_profile
from .fase1_tap import MqttTapProxy

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "out" / "fase1_v2_capture"
FINAL_OUT = ROOT / "out" / "fase1_v2_final_test"
WINDOW = 50
SUB_EVERY = 25
FINAL_PREFIX = "ft"
FINAL_DIR = "final_test"
PRE_PUBLISHES = 1200
N_CLIENTS = 64
MESSAGES = 2450


def _benign_partition_profile(partition: str, index: int, seed: int) -> dict:
    p = partition_profile(partition, index, seed)
    return {**p, "sub_every": SUB_EVERY, "benign_subscribe": True,
            "pre_publishes": None, "post_kind": None}


def _final_profile(index: int, seed: int, prefix: str = FINAL_PREFIX,
                   l2_topics: int = 4) -> dict:
    cid = f"{prefix}{index:03d}"
    base = client_profile("near", index, seed + 100)
    topics = [f"lab/{cid}/t{k}" for k in range(base["n_topics"])]
    if index < 32:
        kind = "benign"
    elif index < 48:
        kind = "compromise_L2"
    else:
        kind = "compromise_L1_sub"
    return {
        **base, "client_id": cid, "partition": FINAL_DIR, "topics": topics,
        "sub_every": SUB_EVERY, "benign_subscribe": True,
        "pre_publishes": PRE_PUBLISHES if kind != "benign" else None,
        "post_kind": kind if kind != "benign" else None,
        "final_kind": kind,
        "l2_topics": int(l2_topics),
        "unauth_target": f"lab/{prefix}000/t0",
    }


def _final_post_profile(prof: dict) -> dict:
    cid = prof["client_id"]
    rng = random.Random(f"final-post:{cid}:{prof.get('seed', 42)}")
    if prof["final_kind"] == "compromise_L2":
        n_l2 = int(prof.get("l2_topics", 4))
        return {
            **prof, "n_topics": n_l2,
            "topics": [f"lab/{cid}/c{k}" for k in range(n_l2)],
            "base_ms": prof["base_ms"], "jitter": prof["jitter"],
            "pl_mean": prof["pl_mean"], "pl_std": prof["pl_std"],
            "qos_p": prof["qos_p"], "retain_p": prof["retain_p"],
            "pause_every": prof["pause_every"], "pause_ms": prof["pause_ms"],
        }
    return {
        **prof, "n_topics": 3,
        "topics": [f"lab/{cid}/t{k}" for k in range(3)],
        "base_ms": rng.uniform(55.0, 85.0), "jitter": rng.uniform(0.1, 0.3),
        "pl_mean": rng.uniform(18.0, 32.0), "pl_std": rng.uniform(1.0, 6.0),
        "qos_p": 0.5, "retain_p": 0.2, "pause_every": 0, "pause_ms": 0.0,
    }


def build_plan(prof: dict, messages: int, seed: int,
               sub_every: int = SUB_EVERY) -> list[dict]:
    """Plan deterministico de eventos (publish/subscribe) para un cliente."""
    rng = random.Random(f"{seed}:v2plan:{prof['client_id']}")
    events: list[dict] = []
    post = _final_post_profile(prof) if prof.get("post_kind") else None
    pre = prof.get("pre_publishes")
    for i in range(messages):
        cur = prof if (post is None or pre is None or i < pre) else post
        dt = cur["base_ms"] * rng.uniform(1.0 - cur["jitter"],
                                          1.0 + cur["jitter"])
        if cur.get("pause_every") and i > 0 and i % cur["pause_every"] == 0:
            dt += cur["pause_ms"]
        topic = cur["topics"][rng.randrange(len(cur["topics"]))]
        plen = max(0, int(round(rng.gauss(cur["pl_mean"], cur["pl_std"]))))
        qos = 1 if rng.random() < cur["qos_p"] else 0
        retain = rng.random() < cur["retain_p"]
        is_attack = bool(post is not None and pre is not None and i >= pre)
        events.append({
            "kind": "publish", "topic": topic, "qos": qos,
            "retain": int(retain), "payload_len": plen,
            "delay_ms": max(2.0, dt), "is_attack": is_attack,
        })
        if prof.get("benign_subscribe") and sub_every > 0 and i > 0 and i % sub_every == 0:
            if post is not None and pre is not None and i >= pre and prof["final_kind"] == "compromise_L1_sub":
                target = prof.get("unauth_target", "lab/ft000/t0")
                events.append({
                    "kind": "subscribe", "topic": target, "qos": 1,
                    "retain": 0, "payload_len": 0, "delay_ms": 0.0,
                    "is_attack": True,
                })
            else:
                target = cur["topics"][rng.randrange(len(cur["topics"]))]
                events.append({
                    "kind": "subscribe", "topic": target, "qos": 0,
                    "retain": 0, "payload_len": 0, "delay_ms": 0.0,
                    "is_attack": bool(post is not None and pre is not None and i >= pre),
                })
    return events


def _align_flags(envs: list[dict], plan: list[dict]) -> tuple[list[bool], int]:
    flags = []
    mism = 0
    j = 0
    for env in envs:
        key = (env["session_event"], env["topic"], int(env["qos"]),
               int(env["retain"]), int(env["payload_len"]))
        found = None
        for k in range(j, min(len(plan), j + 8 + SUB_EVERY)):
            e = plan[k]
            if (e["kind"], e["topic"], int(e["qos"]), int(e["retain"]),
                    int(e["payload_len"])) == key:
                found = k
                break
        if found is None:
            mism += 1
            flags.append(False)
        else:
            flags.append(bool(plan[found]["is_attack"]))
            j = found + 1
    return flags, mism


def _windows(envelopes: list[dict], plans: dict[str, list[dict]] | None,
             stride: int = WINDOW) -> tuple[pd.DataFrame, float, int]:
    by_client: dict[str, list[dict]] = {}
    for env in envelopes:
        by_client.setdefault(env["source_client"], []).append(env)
    rows = []
    max_diff = 0.0
    mism_total = 0
    for cid, envs in sorted(by_client.items()):
        envs = sorted(envs, key=lambda e: e["ts"])
        if plans is not None:
            flags, mism = _align_flags(envs, plans.get(cid, []))
            mism_total += mism
        else:
            flags = [False] * len(envs)
        win = SlidingWindowFeatures(WINDOW)
        for i, env in enumerate(envs):
            vec = win.push(env)
            if vec is None:
                continue
            start = i - WINDOW + 1
            if start % stride != 0:
                continue
            direct = compute_features(
                [parse_envelope(e) for e in envs[i - WINDOW + 1:i + 1]])
            max_diff = max(max_diff, max(abs(a - b) for a, b in zip(vec, direct)))
            n_att = sum(1 for f in flags[start:i + 1] if f)
            frac = n_att / float(WINDOW)
            row = {
                "client_id": cid, "label": int(n_att >= 1),
                "attack_fraction": frac, "n_attack_events": int(n_att),
                "stratum": stratum_of(frac),
                "window_start_ms": envs[start]["ts"],
                "window_end_ms": env["ts"],
            }
            row.update(dict(zip(FEATURE_NAMES, vec)))
            rows.append(row)
    return pd.DataFrame(rows), max_diff, mism_total


def _run(profiles: list[dict], out: Path, messages: int, seed: int,
         plans: dict[str, list[dict]], mode: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    runtime = Path(tempfile.mkdtemp(prefix=f"fase1_v2_{mode}_"))
    broker_proc = None
    tap = None
    try:
        users = {p["client_id"]: secrets.token_hex(16) for p in profiles}
        make_passwd(runtime / "passwd", users)
        acl_lines = []
        for p in profiles:
            acl_lines += [f"user {p['client_id']}",
                          f"topic readwrite lab/{p['client_id']}/#", ""]
        (runtime / "acl").write_text("\n".join(acl_lines), encoding="utf-8")
        (runtime / "broker.log").write_text("", encoding="utf-8")
        (runtime / "mosquitto.conf").write_text(broker_config_real(runtime),
                                                encoding="utf-8")
        broker_proc = subprocess.Popen(
            [str(MOSQUITTO_EXE), "-c", str(runtime / "mosquitto.conf"), "-v"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not wait_port(HOST, BACKEND_PORT, 5.0):
            raise RuntimeError("broker dedicado no abrio backend")
        tap = MqttTapProxy(HOST, LISTEN_PORT, HOST, BACKEND_PORT,
                           out / "tap_events.jsonl")
        tap.start()
        time.sleep(0.3)
        clients = {}
        for p in profiles:
            c = WaitClient(p["client_id"], p["client_id"], users[p["client_id"]])
            rc = c.connect()
            if rc != 0:
                raise RuntimeError(f"{p['client_id']} no conecto rc={rc}")
            clients[p["client_id"]] = c
        errors: list[str] = []
        t0 = time.time()

        def worker(p: dict) -> None:
            try:
                c = clients[p["client_id"]]
                for ev in plans[p["client_id"]]:
                    if ev["delay_ms"]:
                        time.sleep(max(0.001, ev["delay_ms"] / 1000.0))
                    if ev["kind"] == "publish":
                        c.publish(ev["topic"], b"A" * ev["payload_len"],
                                  qos=ev["qos"], retain=bool(ev["retain"]))
                    else:
                        c.client.subscribe(ev["topic"], qos=ev["qos"])
            except Exception as exc:  # pragma: no cover
                errors.append(f"{p['client_id']}: {exc}")

        threads = [threading.Thread(target=worker, args=(p,), daemon=True)
                   for p in profiles]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=messages * 0.6 + 300)
        elapsed = time.time() - t0
        time.sleep(1.0)
        for c in clients.values():
            c.close()
        manifest = {
            "plan": f"fase1_v2_{mode}", "seed": seed,
            "clients": len(profiles), "messages_per_client": messages,
            "duration_s": round(elapsed, 3), "profiles": profiles,
            "worker_errors": errors,
        }
        (out / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        time.sleep(0.4)
        tap_errors = list(tap.errors)
        tap.stop()
        tap = None
        time.sleep(0.2)
        broker_proc.terminate()
        try:
            broker_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            broker_proc.kill()
            broker_proc.wait(timeout=5)
        (out / "broker.log").write_text(
            (runtime / "broker.log").read_text(encoding="utf-8", errors="replace"),
            encoding="utf-8")
    finally:
        if tap is not None:
            tap.stop()
        if broker_proc is not None and broker_proc.poll() is None:
            broker_proc.kill()
            broker_proc.wait(timeout=5)
        shutil.rmtree(runtime, ignore_errors=True)

    events = [json.loads(l) for l in
              (out / "tap_events.jsonl").read_text(encoding="utf-8").splitlines()
              if l.strip()]
    tap_pubs = [e for e in events if e["packet_type"] == "PUBLISH"]
    tap_subs = []
    for e in events:
        if e["packet_type"] == "SUBSCRIBE":
            for t, q in e.get("topics", []):
                tap_subs.append((e.get("client_id"), t, int(q)))

    def pkey(e):
        return (e["client_id"], e["topic"], int(e["qos"]),
                int(e["retain"]), int(e["payload_len"]))

    exp_pub = Counter()
    exp_sub = Counter()
    for cid, plan in plans.items():
        for ev in plan:
            if ev["kind"] == "publish":
                exp_pub[(cid, ev["topic"], int(ev["qos"]), int(ev["retain"]),
                         int(ev["payload_len"]))] += 1
            else:
                exp_sub[(cid, ev["topic"], int(ev["qos"]))] += 1
    tp = Counter(pkey(e) for e in tap_pubs)
    ts = Counter(tap_subs)
    matched_pub = sum((exp_pub & tp).values())
    matched_sub = sum((exp_sub & ts).values())
    ep = sum(exp_pub.values())
    es = sum(exp_sub.values())
    rec_pub = matched_pub / ep if ep else 0.0
    rec_sub = matched_sub / es if es else 1.0
    envelopes = tap_to_envelopes(events)
    if mode == "final_test":
        windows, parity, mism = _windows(envelopes, plans)
        df1, _, _ = _windows(envelopes, plans, stride=1)
    else:
        windows, parity, mism = _windows(envelopes, None)
        df1, _, _ = _windows(envelopes, None, stride=1)
    if mode == "final_test":
        meta = {p["client_id"]: p for p in profiles}
        windows["final_kind"] = [meta[c]["final_kind"] for c in windows["client_id"]]
    windows.to_csv(out / "windows_stride50.csv", index=False)
    df1.to_csv(out / "windows_stride1.csv", index=False)

    if mode == "final_test":
        att = windows[windows["label"] == 1]
        fam = {
            "compromise_L2": int((att["final_kind"] == "compromise_L2").sum()),
            "compromise_L1_sub": int((att["final_kind"] == "compromise_L1_sub").sum()),
        }
        att.to_csv(out / "attack_windows_stride50.csv", index=False)
        strata = {s: int((att["stratum"] == s).sum())
                  for s in ["1", "2-5", "6-10", "11-25", "26-49", "50"]}
    else:
        fam = {}
        strata = {}
    summary = {
        "plan": f"fase1_v2_{mode}", "seed": seed,
        "clients": len(profiles), "messages_per_client": messages,
        "duration_s": round(elapsed, 3),
        "expected_publishes": int(ep), "captured_publishes": int(len(tap_pubs)),
        "matched_publishes": int(matched_pub), "publish_recovery_frac": float(rec_pub),
        "expected_subscribes": int(es), "captured_subscribes": int(len(tap_subs)),
        "matched_subscribes": int(matched_sub),
        "subscribe_recovery_frac": float(rec_sub),
        "worker_errors": errors, "tap_errors": tap_errors,
        "alignment_mismatches": int(mism),
        "feature_parity_max_abs_diff": float(parity),
        "windows_stride50": int(len(windows)),
        "windows_stride50_attack": int((windows["label"] == 1).sum()),
        "windows_stride50_benign": int((windows["label"] == 0).sum()),
        "attack_windows_by_final_kind": fam,
        "attack_windows_by_stratum": strata,
        "capture_ok": bool(rec_pub >= 0.999 and rec_sub >= 0.99 and
                           len(windows) > 0 and not tap_errors),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def capture_benign(partition: str, out_root: Path = DEFAULT_OUT,
                   clients_n: int | None = None, messages: int | None = None,
                   seed: int = 42) -> dict:
    if mqtt is None:
        raise RuntimeError("paho-mqtt no instalado")
    if partition not in PARTITION_PREFIX:
        raise ValueError(partition)
    if clients_n is None:
        clients_n = 16 if partition == "val" else 64
    if messages is None:
        messages = 800 if partition in ("val", "cal_near", "cal_shift") else 2450
    if wait_port(HOST, LISTEN_PORT, 0.2) or wait_port(HOST, BACKEND_PORT, 0.2):
        raise RuntimeError("puerto 1884/11884 ocupado")
    profiles = [_benign_partition_profile(partition, i, seed)
                for i in range(clients_n)]
    plans = {p["client_id"]: build_plan(p, messages, seed) for p in profiles}
    return _run(profiles, out_root / partition, messages, seed, plans, partition)


def capture_final(out_root: Path = FINAL_OUT, seed: int = 20261230,
                  prefix: str = FINAL_PREFIX, l2_topics: int = 4) -> dict:
    if mqtt is None:
        raise RuntimeError("paho-mqtt no instalado")
    if wait_port(HOST, LISTEN_PORT, 0.2) or wait_port(HOST, BACKEND_PORT, 0.2):
        raise RuntimeError("puerto 1884/11884 ocupado")
    profiles = [_final_profile(i, seed, prefix=prefix, l2_topics=l2_topics)
                for i in range(N_CLIENTS)]
    plans = {p["client_id"]: build_plan(p, MESSAGES, seed) for p in profiles}
    return _run(profiles, out_root / FINAL_DIR, MESSAGES, seed, plans, "final_test")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", default=None)
    ap.add_argument("--final-test", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--clients", type=int, default=None)
    ap.add_argument("--messages", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--final-prefix", default=FINAL_PREFIX)
    ap.add_argument("--l2-topics", type=int, default=4)
    args = ap.parse_args()
    if args.final_test:
        seed = 20261230 if args.seed is None else args.seed
        s = capture_final(FINAL_OUT if args.out is None else args.out, seed,
                          prefix=args.final_prefix, l2_topics=args.l2_topics)
    elif args.partition:
        seed = 42 if args.seed is None else args.seed
        s = capture_benign(args.partition,
                           DEFAULT_OUT if args.out is None else args.out,
                           args.clients, args.messages, seed)
    else:
        raise SystemExit("indicar --partition o --final-test")
    print(json.dumps(s, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
