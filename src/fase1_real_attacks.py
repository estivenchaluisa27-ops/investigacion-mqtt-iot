"""Fase 1 - captura REAL mixta de ataques y benigno concurrente (broker 1884).

Diseno congelado a priori (no se ajusta contra el detector):
- 122 clientes con IDs nuevos de 5 caracteres:
  - 32 benignos near (`abNNN`) que publican en su propio ACL.
  - 90 atacantes (`atNNN`), 30 por familia (flood, compromised, subscribe),
    10 por variante de mimetismo (L0, L1, L2).
- Todos concurrentes en la misma captura, 400 publishes planificados por cliente
  (los L2 flooding agregan rafagas de 5 publishes cada 50 publishes base).
- Flooding:
  - L0: topic `lab/<id>/cmd`, payload 24 B, QoS0, 12-20 ms entre publishes.
  - L1: copia topics benignos (`lab/<id>/t*`) y longitud de payload 18-32 B,
    ritmo alto 15-30 ms, QoS0.
  - L2: copia topic/payload/QoS/ritmo benigno y agrega una rafaga de 5
    publishes rapidos cada 50 publishes base (mimetismo + abuso de rafaga).
- Dispositivo comprometido (publica dentro de su ACL):
  - L0: topics `lab/<id>/c{i%6}`, payload 8-120 B, ritmo 55-85 ms, QoS/retain
    variables.
  - L1: copia topics benignos y payload 18-32 B, ritmo 55-85 ms, QoS1 50 %,
    retain 20 %.
  - L2: copia topic/payload/ritmo/QoS/retain benignos pero rota 4 topics
    (el benigno usa 1-3): abuso sutil multivariable.
- Suscripcion no autorizada:
  - L0: cada 8 publishes un SUBSCRIBE a topic ajeno ingenuo.
  - L1: cada 16 publishes un SUBSCRIBE a `lab/abNNN/t0` (misma longitud y
    profundidad que un topic benigno).
  - L2: cada 50 publishes un SUBSCRIBE al topic ajeno benigno, con perfil de
    publishes benigno (ritmo/QoS copiados).
- Etiqueta de ventana W=50: ataque si contiene >=1 evento marcado ataque.
  Ventanas por cliente, stride 50 para evaluacion no solapada.
- Captura: tap TCP pasivo 127.0.0.1:1884 -> Mosquitto dedicado 127.0.0.1:11884,
  ACL/passwd efimeros, sin payload persistido, sin tocar 1883.

Uso:
    .venv\\Scripts\\python.exe -m src.fase1_real_attacks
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

from .features import (FEATURE_NAMES, SlidingWindowFeatures, compute_features,
                       parse_envelope)
from .fase1_pilot import (HOST, LISTEN_PORT, BACKEND_PORT, MOSQUITTO_EXE,
                          MOSQUITTO_PASSWD_EXE, WaitClient, make_passwd,
                          stratum_of, tap_to_envelopes, wait_port)
from .fase1_real_ood import broker_config_real, client_profile
from .fase1_tap import MqttTapProxy

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "out" / "fase1_real_attacks"
WINDOW = 50
FAMILIES = ["flood", "compromised", "subscribe"]
VARIANTS = ["L0", "L1", "L2"]
N_BENIGN = 32
PER_FAMILY = 30
MESSAGES = 400
PARTITION = "attack_test"


def _benign_profile(index: int, seed: int) -> dict:
    base = client_profile("near", index, seed + 70)
    cid = f"ab{index:03d}"
    return {
        **base,
        "client_id": cid,
        "group": "benign_concurrent",
        "family": "benign",
        "variant": "none",
        "topics": [f"lab/{cid}/t{k}" for k in range(base["n_topics"])],
        "attack_rate": "all",
        "burst_every": 0,
    }


def attack_profile(index: int, seed: int = 42) -> dict:
    family = FAMILIES[index // PER_FAMILY]
    pos = index % PER_FAMILY
    variant = VARIANTS[pos // (PER_FAMILY // 3)]
    rng = random.Random(f"{seed}:attack:{index}")
    cid = f"at{index:03d}"
    own_topics = [f"lab/{cid}/t{k}" for k in range(3)]
    prof = {
        "client_id": cid,
        "group": family,
        "family": family,
        "variant": variant,
        "attack_rate": "all",
        "burst_every": 0,
        "action": "publish",
    }
    if family == "flood":
        if variant == "L0":
            prof.update(base_ms=rng.uniform(12, 20), jitter=rng.uniform(0.1, 0.3),
                        n_topics=1, pl_mean=24.0, pl_std=2.0, qos_p=0.0,
                        retain_p=0.0, pause_every=0, pause_ms=0.0,
                        topics=[f"lab/{cid}/cmd"])
        elif variant == "L1":
            n = rng.choice([1, 2, 3])
            prof.update(base_ms=rng.uniform(15, 30), jitter=rng.uniform(0.1, 0.3),
                        n_topics=n, pl_mean=rng.uniform(18, 32),
                        pl_std=rng.uniform(1, 6), qos_p=0.0, retain_p=0.0,
                        pause_every=0, pause_ms=0.0,
                        topics=[f"lab/{cid}/t{k}" for k in range(n)])
        else:  # L2
            n = rng.choice([1, 2, 3])
            prof.update(base_ms=rng.uniform(70, 160),
                        jitter=rng.uniform(0.05, 0.35), n_topics=n,
                        pl_mean=rng.uniform(18, 32), pl_std=rng.uniform(1, 6),
                        qos_p=rng.uniform(0.0, 0.35), retain_p=0.0,
                        pause_every=0, pause_ms=0.0,
                        topics=[f"lab/{cid}/t{k}" for k in range(n)],
                        burst_every=50)
    elif family == "compromised":
        if variant == "L0":
            prof.update(base_ms=rng.uniform(55, 85), jitter=rng.uniform(0.1, 0.3),
                        n_topics=6, pl_mean=64.0, pl_std=32.0, qos_p=0.5,
                        retain_p=0.2, pause_every=0, pause_ms=0.0,
                        topics=[f"lab/{cid}/c{k}" for k in range(6)],
                        action="compromised_l0")
        elif variant == "L1":
            prof.update(base_ms=rng.uniform(55, 85), jitter=rng.uniform(0.1, 0.3),
                        n_topics=3, pl_mean=rng.uniform(18, 32),
                        pl_std=rng.uniform(1, 6), qos_p=0.5, retain_p=0.2,
                        pause_every=0, pause_ms=0.0,
                        topics=[f"lab/{cid}/t{k}" for k in range(3)])
        else:  # L2
            prof.update(base_ms=rng.uniform(70, 160),
                        jitter=rng.uniform(0.05, 0.35), n_topics=4,
                        pl_mean=rng.uniform(18, 32), pl_std=rng.uniform(1, 6),
                        qos_p=rng.uniform(0.0, 0.35), retain_p=0.0,
                        pause_every=0, pause_ms=0.0,
                        topics=[f"lab/{cid}/t{k}" for k in range(4)])
    else:  # subscribe
        n = rng.choice([1, 2, 3])
        prof.update(base_ms=rng.uniform(70, 160), jitter=rng.uniform(0.05, 0.35),
                    n_topics=n, pl_mean=rng.uniform(18, 32),
                    pl_std=rng.uniform(1, 6), qos_p=rng.uniform(0.0, 0.35),
                    retain_p=0.0, pause_every=0, pause_ms=0.0,
                    topics=[f"lab/{cid}/t{k}" for k in range(n)],
                    attack_rate={"L0": 8, "L1": 16, "L2": 50}[variant],
                    action="subscribe")
    return prof


def _publish_plan(prof: dict, seed: int) -> list[dict]:
    """Plan de eventos por cliente: kind/topic/qos/retain/payload_len/is_attack."""
    rng = random.Random(f"{seed}:plan:{prof['client_id']}")
    events: list[dict] = []
    base_n = MESSAGES
    for i in range(base_n):
        dt = prof["base_ms"] * rng.uniform(1.0 - prof["jitter"],
                                           1.0 + prof["jitter"])
        if prof.get("pause_every") and i > 0 and i % prof["pause_every"] == 0:
            dt += prof["pause_ms"]
        topic = prof["topics"][rng.randrange(len(prof["topics"]))]
        plen = max(0, int(round(rng.gauss(prof["pl_mean"], prof["pl_std"]))))
        qos = 1 if rng.random() < prof["qos_p"] else 0
        retain = rng.random() < prof["retain_p"]
        action = prof.get("action", "publish")
        is_attack = False
        if prof["family"] == "benign":
            is_attack = False
        elif prof["family"] == "flood":
            is_attack = prof["variant"] in ("L0", "L1")
        elif prof["family"] == "compromised":
            is_attack = True
        elif prof["family"] == "subscribe":
            is_attack = False  # los publishes son benignos; ataca el SUBSCRIBE
        events.append({
            "kind": "publish", "topic": topic, "qos": qos,
            "retain": int(retain), "payload_len": plen,
            "delay_ms": max(5.0, dt), "is_attack": is_attack,
        })
        if action == "subscribe" and i > 0 and i % int(prof["attack_rate"]) == 0:
            if prof["variant"] == "L0":
                target = f"lab/foreign_{i}/secret"
            else:
                target = f"lab/ab{rng.randrange(N_BENIGN):03d}/t0"
            events.append({
                "kind": "subscribe", "topic": target,
                "qos": 1 if rng.random() < 0.5 else 0,
                "retain": 0, "payload_len": 0, "delay_ms": 0.0,
                "is_attack": True,
            })
        if prof.get("burst_every") and i > 0 and i % int(prof["burst_every"]) == 0:
            for _ in range(5):
                events.append({
                    "kind": "publish", "topic": topic, "qos": qos,
                    "retain": 0,
                    "payload_len": max(0, int(round(rng.gauss(
                        prof["pl_mean"], prof["pl_std"])))),
                    "delay_ms": 2.0, "is_attack": True,
                })
    return events


def align_attack_flags(envelopes: list[dict], plan: list[dict]) -> tuple[list[bool], int]:
    """Alinea el plan (orden de envio) con los sobres capturados por cliente."""
    flags: list[bool] = []
    mismatches = 0
    j = 0
    for env in envelopes:
        key = (env["session_event"], env["topic"], int(env["qos"]),
               int(env["retain"]), int(env["payload_len"]))
        found = None
        for k in range(j, min(len(plan), j + 8)):
            p = plan[k]
            pk = (p["kind"], p["topic"], int(p["qos"]), int(p["retain"]),
                  int(p["payload_len"]))
            if pk == key:
                found = k
                break
        if found is None:
            mismatches += 1
            flags.append(False)
        else:
            flags.append(bool(plan[found]["is_attack"]))
            j = found + 1
    return flags, mismatches


def build_labeled_windows(envelopes: list[dict], plans: dict[str, list[dict]],
                          stride: int = WINDOW) -> tuple[pd.DataFrame, float, int]:
    by_client: dict[str, list[dict]] = {}
    for env in envelopes:
        by_client.setdefault(env["source_client"], []).append(env)
    rows: list[dict] = []
    max_diff = 0.0
    mismatches_total = 0
    for cid, envs in sorted(by_client.items()):
        envs = sorted(envs, key=lambda e: e["ts"])
        flags, mism = align_attack_flags(envs, plans.get(cid, []))
        mismatches_total += mism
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
                "attack_family": "", "mimetismo": "",
                "window_start_ms": envs[i - WINDOW + 1]["ts"],
                "window_end_ms": env["ts"],
            }
            # familia/variante se rellenan luego desde profiles (por cliente)
            row.update(dict(zip(FEATURE_NAMES, vec)))
            rows.append(row)
    return pd.DataFrame(rows), max_diff, mismatches_total


def run_capture(out_root: Path = DEFAULT_OUT, seed: int = 42) -> dict:
    if mqtt is None:
        raise RuntimeError("paho-mqtt no instalado")
    if wait_port(HOST, LISTEN_PORT, 0.2):
        raise RuntimeError(f"el puerto tap {LISTEN_PORT} ya esta ocupado")
    if wait_port(HOST, BACKEND_PORT, 0.2):
        raise RuntimeError(f"el puerto backend {BACKEND_PORT} ya esta ocupado")
    out = out_root / PARTITION
    out.mkdir(parents=True, exist_ok=True)
    runtime = Path(tempfile.mkdtemp(prefix="fase1_real_attacks_"))
    broker_proc = None
    tap = None
    try:
        profiles = [_benign_profile(i, seed) for i in range(N_BENIGN)]
        profiles += [attack_profile(i, seed) for i in range(len(FAMILIES) * PER_FAMILY)]
        plans = {p["client_id"]: _publish_plan(p, seed) for p in profiles}
        users = {p["client_id"]: secrets.token_hex(16) for p in profiles}
        make_passwd(runtime / "passwd", users)
        acl_lines = []
        for p in profiles:
            acl_lines += [f"user {p['client_id']}",
                          f"topic readwrite lab/{p['client_id']}/#", ""]
        (runtime / "acl").write_text("\n".join(acl_lines), encoding="utf-8")
        (runtime / "broker.log").write_text("", encoding="utf-8")
        (runtime / "mosquitto.conf").write_text(broker_config_real(runtime), encoding="utf-8")
        broker_proc = subprocess.Popen(
            [str(MOSQUITTO_EXE), "-c", str(runtime / "mosquitto.conf"), "-v"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not wait_port(HOST, BACKEND_PORT, 5.0):
            raise RuntimeError("el broker dedicado no abrio el puerto backend")
        tap = MqttTapProxy(HOST, LISTEN_PORT, HOST, BACKEND_PORT,
                           out / "tap_events.jsonl")
        tap.start()
        time.sleep(0.3)
        clients: dict[str, WaitClient] = {}
        for p in profiles:
            c = WaitClient(p["client_id"], p["client_id"], users[p["client_id"]])
            rc = c.connect()
            if rc != 0:
                raise RuntimeError(f"cliente {p['client_id']} no conecto: rc={rc}")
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
                        payload = b"A" * ev["payload_len"]
                        c.publish(ev["topic"], payload, qos=ev["qos"],
                                  retain=bool(ev["retain"]))
                    else:
                        c.client.subscribe(ev["topic"], qos=ev["qos"])
            except Exception as exc:  # pragma: no cover
                errors.append(f"{p['client_id']}: {exc}")

        threads = [threading.Thread(target=worker, args=(p,), daemon=True)
                   for p in profiles]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=240)
        elapsed = time.time() - t0
        time.sleep(1.0)
        for c in clients.values():
            c.close()
        manifest = {
            "plan": "fase1_real_attacks_mixed_test", "partition": PARTITION,
            "seed": seed, "messages_planned_per_client": MESSAGES,
            "duration_s": round(elapsed, 3), "profiles": profiles,
            "plans": plans, "worker_errors": errors,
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
        broker_log = (runtime / "broker.log").read_text(encoding="utf-8", errors="replace")
        (out / "broker.log").write_text(broker_log, encoding="utf-8")
    finally:
        if tap is not None:
            tap.stop()
        if broker_proc is not None and broker_proc.poll() is None:
            broker_proc.kill()
            broker_proc.wait(timeout=5)
        shutil.rmtree(runtime, ignore_errors=True)

    events = [json.loads(line) for line in
              (out / "tap_events.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    tap_pubs = [e for e in events if e["packet_type"] == "PUBLISH"]
    tap_subs = []
    for e in events:
        if e["packet_type"] == "SUBSCRIBE":
            for t, q in e.get("topics", []):
                tap_subs.append((e.get("client_id"), t, int(q)))

    def pkey(e: dict) -> tuple:
        return (e["client_id"], e["topic"], int(e["qos"]),
                int(e["retain"]), int(e["payload_len"]))

    exp_pub_counts = Counter()
    exp_sub_counts = Counter()
    for cid, plan in plans.items():
        for ev in plan:
            if ev["kind"] == "publish":
                exp_pub_counts[(cid, ev["topic"], int(ev["qos"]),
                                int(ev["retain"]), int(ev["payload_len"]))] += 1
            else:
                exp_sub_counts[(cid, ev["topic"], int(ev["qos"]))] += 1
    tp_counts = Counter(pkey(e) for e in tap_pubs)
    tsub_counts = Counter(tap_subs)
    matched_pub = sum((exp_pub_counts & tp_counts).values())
    matched_sub = sum((exp_sub_counts & tsub_counts).values())
    expected_pubs = sum(exp_pub_counts.values())
    expected_subs = sum(exp_sub_counts.values())
    recovery_pub = matched_pub / expected_pubs if expected_pubs else 0.0
    recovery_sub = matched_sub / expected_subs if expected_subs else 1.0

    envelopes = tap_to_envelopes(events)
    windows, parity, mismatches = build_labeled_windows(envelopes, plans, stride=WINDOW)
    meta = {p["client_id"]: p for p in profiles}
    windows["attack_family"] = [
        meta[c]["family"] if int(l) == 1 else
        ("benign" if meta[c]["family"] == "benign" else "queued_benign")
        for c, l in zip(windows["client_id"], windows["label"])
    ]
    windows["mimetismo"] = [meta[c]["variant"] for c in windows["client_id"]]
    windows["group"] = [meta[c]["group"] for c in windows["client_id"]]
    windows.to_csv(out / "windows_stride50.csv", index=False)
    windows_stride1, _, _ = build_labeled_windows(envelopes, plans, stride=1)
    windows_stride1.to_csv(out / "windows_stride1.csv", index=False)

    attack_rows = windows[windows["label"] == 1]
    family_counts = {f: int((attack_rows["attack_family"] == f).sum())
                     for f in FAMILIES}
    strata_counts = {s: int((attack_rows["stratum"] == s).sum())
                     for s in ["1", "2-5", "6-10", "11-25", "26-49", "50"]}
    summary = {
        "plan": "fase1_real_attacks_mixed_test",
        "partition": PARTITION, "seed": seed,
        "clients": len(profiles), "benign_clients": N_BENIGN,
        "attack_clients": len(FAMILIES) * PER_FAMILY,
        "duration_s": round(elapsed, 3),
        "expected_publishes": int(expected_pubs),
        "captured_publishes": int(len(tap_pubs)),
        "matched_publishes": int(matched_pub),
        "publish_recovery_frac": float(recovery_pub),
        "expected_subscribes": int(expected_subs),
        "captured_subscribes": int(len(tap_subs)),
        "matched_subscribes": int(matched_sub),
        "subscribe_recovery_frac": float(recovery_sub),
        "worker_errors": errors, "tap_errors": tap_errors,
        "alignment_mismatches": int(mismatches),
        "feature_parity_max_abs_diff": float(parity),
        "windows_stride50_total": int(len(windows)),
        "windows_stride50_benign_label0": int((windows["label"] == 0).sum()),
        "windows_stride50_attack_label1": int((windows["label"] == 1).sum()),
        "attack_windows_by_family": family_counts,
        "attack_windows_by_stratum": strata_counts,
        "attack_windows_by_family_stratum": {
            f: {s: int(((attack_rows["attack_family"] == f) &
                        (attack_rows["stratum"] == s)).sum())
                for s in strata_counts}
            for f in FAMILIES
        },
        "attack_windows_by_variant": {
            v: int((attack_rows["mimetismo"] == v).sum())
            for v in VARIANTS
        },
        "capture_ok": bool(recovery_pub >= 0.999 and recovery_sub >= 0.99 and
                           len(windows) > 0 and not tap_errors),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Captura real mixta de ataques Fase 1")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run_capture(args.out, args.seed), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
