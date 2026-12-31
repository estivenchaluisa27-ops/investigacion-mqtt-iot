"""Fase 1 v3.3 - hibrido CUSUM Mahalanobis por cliente + regla ACL.

Enmienda 33 (Fase 2, preregistro). El componente estadistico es un CUSUM
unilateral por cliente sobre el score Mahalanobis de las 12 features actuales:
la media/desvio y la covarianza se ajustan SOLO con `train` benigno v2, y el
umbral se calibra SOLO con pools benignos fijos (cal+holdout+val2+val3) por
perfil near/shift mediante cluster bootstrap de clientes. No usa ataques para
elegir el umbral.

La capa de reglas es determinista y observable en el tap: un SUBSCRIBE a un
topic fuera del prefijo ACL del cliente (`lab/<client_id>/#`) dispara alarma.
El hibrido es OR(regla, CUSUM); se reportan ambos componentes por separado.

`attack_val5` y `val5_*` ya estan quemados: cualquier evaluacion sobre ellos
es exploratoria y no confirmatoria. La captura nueva se pospone hasta congelar
el umbral de este modulo.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .fase1_tau_protocol import (
    count_fa,
    exposure_hours,
    threshold_cluster_bootstrap,
)
from .fase1_v2_capture import DEFAULT_OUT
from .fase1_v3_data import CAL_BLOCKS, read_block_windows
from .fase1_v32_model_screen import cusum_scores
from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fase1_v33_hybrid_cusum"
ATTACK_CSV = (ROOT / "out" / "fase1_v3_attack_val5" / "final_test"
              / "windows_stride50.csv")
ATTACK_TAP = (ROOT / "out" / "fase1_v3_attack_val5" / "final_test"
              / "tap_events.jsonl")
TARGETS_FA_PER_HOUR = (0.1, 0.5, 1.0, 2.0)
PRIMARY_TARGET = 1.0
CUSUM_K = 1.0
BOOTSTRAP_ALPHA = 0.95
BOOTSTRAP_RESAMPLES = 400
BOOTSTRAP_SEEDS = (42, 43, 44)
ALLOWED_PREFIX_TEMPLATE = "lab/{client_id}/"
SCOPE = (
    "Enmienda 33 (Fase 2): preregistro del hibrido CUSUM Mahalanobis por "
    "cliente + regla ACL. Umbral calibrado solo con pools benignos fijos; "
    "attack_val5/val5 quemados, evaluacion exploratoria; sin captura nueva "
    "hasta congelar umbral."
)


def fit_mahalanobis_model(train_df: pd.DataFrame) -> dict[str, Any]:
    """Ajusta scaler, covarianza regularizada y referencia robusta CUSUM."""
    X = train_df[list(FEATURE_NAMES)].to_numpy(float)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Z = (X - mean) / std
    cov = np.cov(Z, rowvar=False)
    cov = cov + 1e-3 * np.eye(cov.shape[0])
    cov_inv = np.linalg.pinv(cov)
    train_scores = np.einsum("ij,jk,ik->i", Z, cov_inv, Z)
    ref_median = float(np.median(train_scores))
    ref_iqr = float(np.quantile(train_scores, 0.75)
                    - np.quantile(train_scores, 0.25))
    if ref_iqr <= 0:
        ref_iqr = 1.0
    return {
        "mean": mean,
        "std": std,
        "cov_inv": cov_inv,
        "ref_median": ref_median,
        "ref_iqr": ref_iqr,
    }


def mahalanobis_scores(df: pd.DataFrame,
                       model: dict[str, Any]) -> np.ndarray:
    X = df[list(FEATURE_NAMES)].to_numpy(float)
    Z = (X - model["mean"]) / model["std"]
    return np.einsum("ij,jk,ik->i", Z, model["cov_inv"], Z)


def score_cusum(df: pd.DataFrame, model: dict[str, Any],
                k: float = CUSUM_K) -> np.ndarray:
    maha = mahalanobis_scores(df, model)
    return cusum_scores(df, maha, model["ref_median"], model["ref_iqr"], k)


def calibrate_threshold(cal_df: pd.DataFrame, cusum: np.ndarray,
                        target_hour: float, alpha: float = BOOTSTRAP_ALPHA,
                        n_boot: int = BOOTSTRAP_RESAMPLES,
                        seed: int = 42) -> float:
    """Umbral CUSUM por cluster bootstrap de clientes benignos."""
    return float(threshold_cluster_bootstrap(
        cal_df, cusum, target_hour, alpha=alpha, n_boot=n_boot, seed=seed))


def evaluate_scores(df: pd.DataFrame, scores: np.ndarray,
                    threshold: float) -> dict[str, float]:
    """Metricas con alarma score >= threshold (coherente con count_fa)."""
    y = df["label"].to_numpy() == 1
    kind = (df["final_kind"].astype(str).to_numpy()
            if "final_kind" in df.columns
            else np.array(["benign"] * len(df)))
    det = np.asarray(scores, dtype=float) >= float(threshold)
    benign = ~y
    l2 = y & (kind == "compromise_L2")
    l1 = y & (kind == "compromise_L1_sub")
    return {
        "false_alarms": int(det[benign].sum()),
        "benign_windows": int(benign.sum()),
        "recall_global": float(det[y].mean()) if y.any() else float("nan"),
        "recall_L2": float(det[l2].mean()) if l2.any() else float("nan"),
        "recall_L1_sub": float(det[l1].mean()) if l1.any() else float("nan"),
        "n_L2": int(l2.sum()),
        "n_L1_sub": int(l1.sum()),
    }


def load_tap_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def rule_alarms_from_events(events: Iterable[dict[str, Any]],
                            windows_df: pd.DataFrame,
                            allowed_prefix_template: str = ALLOWED_PREFIX_TEMPLATE
                            ) -> np.ndarray:
    """Marca ventanas con SUBSCRIBE fuera del prefijo ACL del cliente."""
    by_client: dict[str, list[float]] = {}
    for e in events:
        if e.get("packet_type") != "SUBSCRIBE":
            continue
        if e.get("direction", "c2b") != "c2b":
            continue
        cid = str(e.get("client_id", ""))
        prefix = allowed_prefix_template.format(client_id=cid)
        ts = float(e.get("ts_ms", 0.0))
        for topic, _qos in e.get("topics", []):
            if not str(topic).startswith(prefix):
                by_client.setdefault(cid, []).append(ts)
    out = np.zeros(len(windows_df), dtype=bool)
    for idx, row in enumerate(windows_df.itertuples(index=False)):
        cid = str(getattr(row, "client_id"))
        ts_list = by_client.get(cid)
        if not ts_list:
            continue
        start = float(getattr(row, "window_start_ms"))
        end = float(getattr(row, "window_end_ms"))
        out[idx] = any(start <= t <= end for t in ts_list)
    return out


def hybrid_alarms(cusum: np.ndarray, threshold: float,
                  rule: np.ndarray | None = None) -> np.ndarray:
    alarm = np.asarray(cusum, dtype=float) >= float(threshold)
    if rule is not None:
        alarm = alarm | np.asarray(rule, dtype=bool)
    return alarm


def evaluate_hybrid(df: pd.DataFrame, cusum: np.ndarray, threshold: float,
                    rule: np.ndarray | None = None) -> dict[str, dict[str, float]]:
    out = {
        "cusum": evaluate_scores(df, cusum, threshold),
    }
    if rule is not None:
        out["rule"] = evaluate_scores(df, rule.astype(float), 0.5)
    hyb = hybrid_alarms(cusum, threshold, rule)
    out["hybrid"] = evaluate_scores(df, hyb.astype(float), 0.5)
    return out


def _profile_pool(data_root: Path, profile: str) -> pd.DataFrame:
    parts = [read_block_windows(b, data_root) for b in CAL_BLOCKS[profile]]
    return pd.concat(parts, ignore_index=True)


def calibrate_profiles(data_root: Path = DEFAULT_OUT,
                       targets: Iterable[float] = TARGETS_FA_PER_HOUR,
                       seeds: Iterable[int] = BOOTSTRAP_SEEDS,
                       alpha: float = BOOTSTRAP_ALPHA,
                       n_boot: int = BOOTSTRAP_RESAMPLES
                       ) -> tuple[dict[str, Any], pd.DataFrame, dict[str, pd.DataFrame]]:
    train = read_block_windows("train", data_root)
    model = fit_mahalanobis_model(train)
    rows: list[dict[str, Any]] = []
    pools: dict[str, pd.DataFrame] = {}
    for profile in ("near", "shift"):
        pool = _profile_pool(data_root, profile)
        pools[profile] = pool
        cusum = score_cusum(pool, model)
        hours = exposure_hours(pool)
        for target in targets:
            for seed in seeds:
                thr = calibrate_threshold(pool, cusum, target, alpha=alpha,
                                          n_boot=n_boot, seed=int(seed))
                fa = count_fa(cusum, thr)
                rows.append({
                    "profile": profile,
                    "target_fa_per_hour": float(target),
                    "bootstrap_seed": int(seed),
                    "bootstrap_alpha": float(alpha),
                    "bootstrap_resamples": int(n_boot),
                    "threshold": float(thr),
                    "cal_windows": int(len(pool)),
                    "cal_hours": float(hours),
                    "cal_false_alarms": int(fa),
                    "cal_fa_per_hour": float(fa / hours) if hours else float("nan"),
                })
    return model, pd.DataFrame(rows), pools


def run(out_dir: Path = OUT, data_root: Path = DEFAULT_OUT,
        attack_csv: Path = ATTACK_CSV, attack_tap: Path = ATTACK_TAP,
        targets: Iterable[float] = TARGETS_FA_PER_HOUR,
        seeds: Iterable[int] = BOOTSTRAP_SEEDS) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, thresholds_df, pools = calibrate_profiles(
        data_root=data_root, targets=targets, seeds=seeds)
    thresholds_df.to_csv(out_dir / "thresholds.csv", index=False)

    primary = thresholds_df[
        (thresholds_df["target_fa_per_hour"] == PRIMARY_TARGET)
        & (thresholds_df["bootstrap_seed"] == 42)
    ].set_index("profile")
    if set(primary.index) != {"near", "shift"}:
        raise RuntimeError("faltan umbrales primarios near/shift")

    attack = pd.read_csv(attack_csv)
    required = set(FEATURE_NAMES) | {"label", "final_kind", "client_id",
                                     "window_start_ms", "window_end_ms"}
    missing = sorted(required.difference(attack.columns))
    if missing:
        raise ValueError(f"attack_csv: faltan columnas {missing}")
    attack_cusum = score_cusum(attack, model)
    rule = None
    if Path(attack_tap).exists():
        rule = rule_alarms_from_events(load_tap_events(Path(attack_tap)), attack)

    # attack_val5 usa perfil near; se reporta tambien shift como sensibilidad.
    evals: dict[str, Any] = {}
    for profile in ("near", "shift"):
        thr = float(primary.loc[profile, "threshold"])
        evals[profile] = evaluate_hybrid(attack, attack_cusum, thr, rule)
        evals[profile]["threshold"] = thr

    benign_attack = attack["label"].to_numpy() == 0
    bhours = exposure_hours(attack.loc[benign_attack])
    summary = {
        "plan": "fase1_v33_hybrid_cusum",
        "enmienda": 33,
        "scope": SCOPE,
        "cusum_k": CUSUM_K,
        "primary_target_fa_per_hour": PRIMARY_TARGET,
        "bootstrap_alpha": BOOTSTRAP_ALPHA,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seeds": [int(s) for s in seeds],
        "targets": [float(t) for t in targets],
        "calibration_pools": {k: sorted(v) for k, v in CAL_BLOCKS.items()},
        "attack_benign_hours": float(bhours),
        "attack_csv": str(attack_csv),
        "attack_tap": str(attack_tap) if Path(attack_tap).exists() else None,
        "thresholds_primary_seed42": {
            p: float(primary.loc[p, "threshold"]) for p in ("near", "shift")
        },
        "exploratory_attack_val5": evals,
        "note": ("attack_val5 esta quemado; resultados exploratorios. "
                 "La captura nueva no se lanza hasta congelar el umbral."),
    }
    (out_dir / "hybrid_cusum_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v33-hybrid] escrito en {out_dir}; filas umbral={len(thresholds_df)}",
          flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Hibrido CUSUM Mahalanobis Enmienda 33")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--attack-csv", type=Path, default=ATTACK_CSV)
    ap.add_argument("--attack-tap", type=Path, default=ATTACK_TAP)
    args = ap.parse_args()
    run(out_dir=args.out_dir, data_root=args.data_root,
        attack_csv=args.attack_csv, attack_tap=args.attack_tap)


if __name__ == "__main__":
    main()
