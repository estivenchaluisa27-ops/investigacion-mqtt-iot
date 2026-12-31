"""Cribado exploratorio de familias de modelos sobre las 12 features actuales.

Enmienda 32 (desarrollo, NO confirmatoria). El objetivo es responder una
pregunta de ingenieria: si se abandona el VAE, que familias de modelos merecen
la pena con el contrato de 12 features agregadas. Se usan bloques ya quemados:
- ajuste no supervisado: `train` benigno v2;
- ajuste supervisado: `attack_val4` (usado solo como desarrollo);
- evaluacion: `attack_val5` (ya quemado).

Los umbrales de las filas `oracle_test_fpr` se eligen con los benignos de
`attack_val5` para igualar FPR; son una cota optimista de cribado, no un
umbral desplegable. `mahalanobis_cusum_k1_trainmax` usa el maximo CUSUM del
`train` benigno, que si es un umbral fuera de la muestra de evaluacion.

No reentrena el VAE, no recalibra nada confirmatorio y no autoriza ninguna
afirmacion de superioridad. Cualquier ganador de este cribado necesita
preregistro y captura nueva.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from .features import FEATURE_NAMES
from .fase1_tau_protocol import exposure_hours
from .fase1_v2_capture import DEFAULT_OUT
from .fase1_v3_data import read_block_windows

ROOT = Path(__file__).resolve().parents[1]
FINAL4 = ROOT / "out" / "fase1_v3_attack_val4" / "final_test" / "windows_stride50.csv"
FINAL5 = ROOT / "out" / "fase1_v3_attack_val5" / "final_test" / "windows_stride50.csv"
OUT = ROOT / "out" / "fase1_v32_model_screen"

SEEDS = (42, 43, 44)
TARGET_FPRS = (0.0, 0.005)
CUSUM_K = 1.0

SUPERVISED = (
    "logreg",
    "mlp32_16",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
)
ONE_CLASS = (
    "max_abs_z_12",
    "mahalanobis_12",
    "gmm3",
    "gmm8",
    "pca3",
    "pca5",
    "knn20",
    "ocsvm",
    "isolation_forest",
    "lof",
)
METHODS = (
    ("rule_distinct_topics", "oracle_test_fpr"),
    *[(m, "oracle_test_fpr") for m in ONE_CLASS],
    *[(m, "oracle_test_fpr") for m in SUPERVISED],
    ("mahalanobis_cusum_k1", "oracle_test_fpr"),
    ("mahalanobis_cusum_k1_trainmax", "train_benign_max"),
)


def _features(df: pd.DataFrame) -> np.ndarray:
    return df[list(FEATURE_NAMES)].to_numpy(float)


def fit_scaler(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Media/desvio con columnas constantes protegidas (igual que v3)."""
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std


def apply_scaler(X: np.ndarray, mean: np.ndarray,
                 std: np.ndarray) -> np.ndarray:
    return (np.asarray(X, dtype=float) - mean) / std


def evaluate_scores(df: pd.DataFrame, scores: np.ndarray,
                    threshold: float) -> dict[str, float]:
    """Metricas de deteccion con score > threshold (mayor = mas anomalo)."""
    y = df["label"].to_numpy() == 1
    kind = df["final_kind"].astype(str).to_numpy()
    det = np.asarray(scores, dtype=float) > float(threshold)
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


def threshold_for_target(benign_scores: np.ndarray,
                         target_fpr: float) -> float:
    """Umbral por cuantil benigno; 0.0 usa el maximo benigno."""
    b = np.asarray(benign_scores, dtype=float)
    if len(b) == 0:
        raise ValueError("sin scores benignos para calibrar umbral")
    if target_fpr <= 0.0:
        return float(np.max(b))
    if target_fpr >= 1.0:
        return float(np.min(b) - 1e-12)
    return float(np.quantile(b, 1.0 - target_fpr))


def cusum_scores(df: pd.DataFrame, scores: np.ndarray, ref_median: float,
                 ref_iqr: float, k: float = CUSUM_K) -> np.ndarray:
    """CUSUM por cliente sobre el score estandarizado robusto.

    `df` debe tener client_id y window_start_ms. Devuelve un score por fila
    en el orden original de `df`; el estado CUSUM se reinicia por cliente.
    """
    z = (np.asarray(scores, dtype=float) - ref_median) / ref_iqr
    tmp = pd.DataFrame({
        "pos": np.arange(len(df)),
        "client_id": df["client_id"].astype(str).to_numpy(),
        "ts": df["window_start_ms"].astype(float).to_numpy(),
        "z": z,
    }).sort_values(["client_id", "ts"])
    out = np.zeros(len(df), dtype=float)
    for _, group in tmp.groupby("client_id", sort=False):
        run = 0.0
        for pos, value in zip(group["pos"].to_numpy(), group["z"].to_numpy()):
            run = max(0.0, run + float(value) - float(k))
            out[int(pos)] = run
    return out


def _mahalanobis_scores(train_scaled: np.ndarray,
                        test_scaled: np.ndarray) -> np.ndarray:
    cov = np.cov(train_scaled, rowvar=False)
    cov = cov + 1e-3 * np.eye(cov.shape[0])
    inv = np.linalg.pinv(cov)
    return np.einsum("ij,jk,ik->i", test_scaled, inv, test_scaled)


def _fit_one_class(method: str, seed: int, Xb_scaled: np.ndarray,
                   Xs_scaled: np.ndarray) -> np.ndarray:
    if method == "mahalanobis_12":
        return _mahalanobis_scores(Xb_scaled, Xs_scaled)
    if method == "gmm3" or method == "gmm8":
        k = 3 if method == "gmm3" else 8
        model = GaussianMixture(n_components=k, covariance_type="diag",
                                reg_covar=1e-3, random_state=seed)
        model.fit(Xb_scaled)
        return -model.score_samples(Xs_scaled)
    if method in ("pca3", "pca5"):
        k = 3 if method == "pca3" else 5
        model = PCA(n_components=k, svd_solver="full").fit(Xb_scaled)
        recon = model.inverse_transform(model.transform(Xs_scaled))
        return np.mean((Xs_scaled - recon) ** 2, axis=1)
    if method == "knn20":
        model = NearestNeighbors(n_neighbors=20).fit(Xb_scaled)
        dist, _ = model.kneighbors(Xs_scaled)
        return dist.mean(axis=1)
    if method == "ocsvm":
        model = OneClassSVM(gamma="scale", nu=0.01).fit(Xb_scaled)
        return -model.decision_function(Xs_scaled)
    if method == "isolation_forest":
        model = IsolationForest(n_estimators=300, contamination=0.01,
                                random_state=seed)
        model.fit(Xb_scaled)
        return -model.score_samples(Xs_scaled)
    if method == "lof":
        model = LocalOutlierFactor(n_neighbors=20, novelty=True,
                                   contamination=0.01)
        model.fit(Xb_scaled)
        return -model.score_samples(Xs_scaled)
    raise ValueError(f"metodo one-class desconocido: {method!r}")


def _fit_supervised(method: str, seed: int, Xtr: np.ndarray,
                    ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    if method == "logreg":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        )
    elif method == "mlp32_16":
        model = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000,
                          early_stopping=True, random_state=seed),
        )
    elif method == "random_forest":
        model = RandomForestClassifier(
            n_estimators=300, random_state=seed, n_jobs=-1,
            class_weight="balanced_subsample")
    elif method == "extra_trees":
        model = ExtraTreesClassifier(
            n_estimators=300, random_state=seed, n_jobs=-1,
            class_weight="balanced_subsample")
    elif method == "hist_gradient_boosting":
        model = HistGradientBoostingClassifier(random_state=seed)
    else:
        raise ValueError(f"metodo supervisado desconocido: {method!r}")
    model.fit(Xtr, ytr)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(Xte)[:, 1]
    return model.decision_function(Xte)


def screen(train_benign: pd.DataFrame, attack4: pd.DataFrame,
           attack5: pd.DataFrame, seeds=SEEDS,
           val5_near: pd.DataFrame | None = None
           ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Ejecuta el cribado y devuelve (per_seed, summary, meta)."""
    Xb = _features(train_benign)
    X4 = _features(attack4)
    X5 = _features(attack5)
    y4 = attack4["label"].to_numpy() == 1
    y5 = attack5["label"].to_numpy() == 1
    benign5 = (~y5)
    mean, std = fit_scaler(Xb)
    Zb = apply_scaler(Xb, mean, std)
    Z5 = apply_scaler(X5, mean, std)
    bhours = float(exposure_hours(attack5.loc[benign5]))

    # Referencia robusta del score Mahalanobis benigno de train para CUSUM.
    s_train_maha = _mahalanobis_scores(Zb, Zb)
    ref_med = float(np.median(s_train_maha))
    ref_iqr = float(np.quantile(s_train_maha, 0.75)
                    - np.quantile(s_train_maha, 0.25))
    if ref_iqr <= 0:
        ref_iqr = 1.0
    train_cusum = cusum_scores(train_benign, s_train_maha, ref_med,
                               ref_iqr, CUSUM_K)
    train_cusum_max = float(np.max(train_cusum))

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        seed = int(seed)
        scores: dict[str, np.ndarray] = {}
        scores["rule_distinct_topics"] = attack5["distinct_topics"].to_numpy(float)
        scores["max_abs_z_12"] = np.max(
            np.abs((X5 - mean) / std), axis=1)
        for method in ONE_CLASS:
            if method == "max_abs_z_12":
                continue
            scores[method] = _fit_one_class(method, seed, Zb, Z5)
        for method in SUPERVISED:
            scores[method] = _fit_supervised(method, seed, X4, y4, X5)
        maha5 = _mahalanobis_scores(Zb, Z5)
        cusum5 = cusum_scores(attack5, maha5, ref_med, ref_iqr, CUSUM_K)
        scores["mahalanobis_cusum_k1"] = cusum5
        scores["mahalanobis_cusum_k1_trainmax"] = cusum5

        for target_fpr in TARGET_FPRS:
            for method, source in METHODS:
                s = scores[method]
                if source == "train_benign_max":
                    if target_fpr != 0.0:
                        continue
                    thr = train_cusum_max
                    threshold_source = "train_benign_max"
                else:
                    thr = threshold_for_target(s[benign5], target_fpr)
                    threshold_source = "oracle_test_fpr"
                met = evaluate_scores(attack5, s, thr)
                rows.append({
                    "method": method,
                    "seed": seed,
                    "target_fpr": float(target_fpr),
                    "threshold_source": threshold_source,
                    "threshold": float(thr),
                    "benign_hours": bhours,
                    "fa_per_hour": (float(met["false_alarms"] / bhours)
                                    if bhours else float("nan")),
                    **met,
                })

    per_seed = pd.DataFrame(rows)
    summary = per_seed.groupby(
        ["method", "target_fpr", "threshold_source"], sort=False
    ).agg(
        n_seeds=("seed", "nunique"),
        threshold_mean=("threshold", "mean"),
        false_alarms_mean=("false_alarms", "mean"),
        fa_per_hour_mean=("fa_per_hour", "mean"),
        recall_global=("recall_global", "mean"),
        recall_L2=("recall_L2", "mean"),
        recall_L1_sub=("recall_L1_sub", "mean"),
        recall_global_min=("recall_global", "min"),
        recall_global_max=("recall_global", "max"),
    ).reset_index()
    meta = {
        "plan": "fase1_v32_model_screen",
        "enmienda": 32,
        "scope": ("exploratorio, datos quemados attack_val4/attack_val5; "
                  "umbrales oracle_test_fpr son cota optimista; no confirmatorio; "
                  "sin validez externa"),
        "seeds": [int(s) for s in seeds],
        "target_fprs": list(TARGET_FPRS),
        "cusum_k": CUSUM_K,
        "cusum_trainmax_threshold": train_cusum_max,
        "n_benign_test": int(benign5.sum()),
        "n_attack_test": int(y5.sum()),
        "benign_hours": bhours,
        "summary": summary.to_dict(orient="records"),
    }
    if val5_near is not None:
        zv = apply_scaler(_features(val5_near), mean, std)
        maha_v = _mahalanobis_scores(Zb, zv)
        cusum_v = cusum_scores(val5_near, maha_v, ref_med, ref_iqr, CUSUM_K)
        meta["cusum_trainmax_val5_near_false_alarms"] = int(
            (cusum_v > train_cusum_max).sum())
        meta["cusum_trainmax_val5_near_windows"] = int(len(val5_near))
    return per_seed, summary, meta


def run(out_dir: Path = OUT, data_root: Path = DEFAULT_OUT,
        final4: Path = FINAL4, final5: Path = FINAL5,
        seeds=SEEDS) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_benign = read_block_windows("train", data_root)
    attack4 = pd.read_csv(final4)
    attack5 = pd.read_csv(final5)
    val5_near = read_block_windows("val5_near", data_root)
    required = set(FEATURE_NAMES) | {"label", "final_kind", "client_id",
                                     "window_start_ms"}
    for name, df in (("attack4", attack4), ("attack5", attack5)):
        missing = sorted(required.difference(df.columns))
        if missing:
            raise ValueError(f"{name}: faltan columnas {missing}")
    per_seed, summary, meta = screen(
        train_benign, attack4, attack5, seeds, val5_near=val5_near)
    per_seed.to_csv(out_dir / "per_seed.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "screen_summary.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v32-screen] escrito en {out_dir}; filas={len(per_seed)}",
          flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Cribado exploratorio Enmienda 32")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--final4", type=Path, default=FINAL4)
    ap.add_argument("--final5", type=Path, default=FINAL5)
    args = ap.parse_args()
    run(out_dir=args.out_dir, data_root=args.data_root,
        final4=args.final4, final5=args.final5)


if __name__ == "__main__":
    main()
