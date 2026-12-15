"""Unified evaluation metric aggregation and plotting utilities across notebooks.

Shared across `04_dit.ipynb`, `05_tangoflux.ipynb`, and `08_eval.ipynb` so every model family
and every evaluation split (`val` for model selection, `test` for final reporting) uses:

1. **Identical per-model metric dictionaries & DataFrame schemas** (`evaluate_model_suite`,
   `evaluate_perch_suite`, `summarize_avex_leaderboard`, `build_master_scorecard`).
2. **Consistent colors, typography, and multi-model layouts** (automatic grid wrapping when
   comparing many checkpoints, non-overlapping legends, and deterministic palettes).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, f1_score

from common.constants import CALL_TYPES, CLASSES
from utils.labels import label_to_id

from .metrics import (
    ACOUSTIC_FEATURE_KEYS,
    acoustic_feature_distances,
    cosine_similarity_metrics,
    distribution_metrics,
    memorization_metrics,
    ndb_and_jsd,
)
from .perch import fit_perch_probes, predict_perch_probes

ACOUSTIC_SHORT_LABELS: Dict[str, str] = {
    "spectral_centroid_hz": "Centroid",
    "spectral_bandwidth_hz": "Bandwidth",
    "spectral_flatness": "Flatness",
    "hf_energy_ratio": "HF >8kHz",
    "active_duration_s": "Duration",
    "rms_db": "RMS dB",
}


# ---------------------------------------------------------------------------
# 1. Plot styling, slugs & deterministic color palettes
# ---------------------------------------------------------------------------


def apply_eval_plot_style() -> None:
    """Apply consistent Matplotlib defaults across all evaluation notebooks."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def model_slug(name: str) -> str:
    """Convert a human-readable model label into a filesystem-safe directory slug."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def build_model_palette(model_names: Sequence[str]) -> Dict[str, Any]:
    """Build a deterministic color mapping (`Real (...)` always slate gray; models distinct).

    Uses `tab10` for up to 10 generative models and switches to `tab20` when comparing more
    than 10 models so distinct checkpoints remain visually distinguishable across every chart.
    """
    gen_names = [m for m in model_names if not str(m).startswith("Real (")]
    cmap_colors = plt.cm.tab10.colors if len(gen_names) <= 10 else plt.cm.tab20.colors

    palette: Dict[str, Any] = {}
    gen_idx = 0
    for name in model_names:
        if str(name).startswith("Real ("):
            palette[name] = "#4a5568"
        else:
            palette[name] = cmap_colors[gen_idx % len(cmap_colors)]
            gen_idx += 1
    return palette


def _finalize_figure(fig: plt.Figure, *, show: bool) -> Optional[plt.Figure]:
    """Display and close `fig` when `show=True` (avoiding Jupyter double-render), else return it."""
    if show:
        plt.show()
        plt.close(fig)
        return None
    return fig


def _place_legend(
    ax: plt.Axes,
    n_items: int,
    *,
    loc: str = "best",
    fontsize: float = 8.5,
    outside_threshold: int = 5,
) -> None:
    """Place legend cleanly inside for small model counts or outside right for many models."""
    if n_items > outside_threshold:
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            frameon=False,
            fontsize=max(7.5, fontsize - 0.5),
        )
    else:
        ax.legend(loc=loc, fontsize=fontsize)


# ---------------------------------------------------------------------------
# 2. Shared split sampling & standardized per-model metric builders
# ---------------------------------------------------------------------------


def sample_split_rows(
    df_active: pd.DataFrame,
    split_name: str,
    active_pairs: Sequence[Tuple[str, str]],
    *,
    max_per_pair: Optional[int] = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample a balanced reference subset per `(species, calltype)` pair from a split."""
    rng = np.random.default_rng(seed)
    sub = df_active[df_active["split"] == split_name]
    parts: List[pd.DataFrame] = []
    for sp, ct in active_pairs:
        grp = sub[(sub["species"] == sp) & (sub["calltype"] == ct)]
        if grp.empty:
            continue
        if max_per_pair is not None and len(grp) > max_per_pair:
            grp = grp.iloc[rng.choice(len(grp), size=max_per_pair, replace=False)]
        parts.append(grp)
    if not parts:
        return sub.iloc[0:0].copy()
    return pd.concat(parts, ignore_index=True)


def l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization with zero-norm safeguard."""
    arr = np.asarray(x, dtype=np.float64)
    return arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12, None)


def compute_class_separation(
    embs: np.ndarray,
    pair_labels: Sequence[str],
    pair_names: Sequence[str],
) -> Dict[str, Any]:
    """Compute 10x10 class-centroid cosine similarity matrix and inter/intra separation ratio."""
    u = l2_normalize_rows(embs)
    centroids: List[np.ndarray] = []
    intra_dists: List[float] = []
    present_mask: List[bool] = []
    for pn in pair_names:
        idx = [i for i, lbl in enumerate(pair_labels) if lbl == pn]
        if not idx:
            centroids.append(np.zeros(u.shape[1], dtype=np.float64))
            present_mask.append(False)
            continue
        present_mask.append(True)
        sub = u[idx]
        centroids.append(l2_normalize_rows(sub.mean(axis=0, keepdims=True))[0])
        if len(sub) >= 2:
            d_sub = 1.0 - np.clip(sub @ sub.T, -1.0, 1.0)
            intra_dists.append(
                float((d_sub.sum() - np.trace(d_sub)) / (len(sub) * (len(sub) - 1)))
            )

    c_mat = np.stack(centroids, axis=0)
    sim_mat = np.clip(c_mat @ c_mat.T, -1.0, 1.0)
    k = len(pair_names)
    present_arr = np.asarray(present_mask, dtype=bool)
    valid_off = (~np.eye(k, dtype=bool)) & np.outer(present_arr, present_arr)
    inter_sim = float(sim_mat[valid_off].mean()) if valid_off.any() else 0.0
    inter_dist = 1.0 - inter_sim
    intra_dist = float(np.mean(intra_dists)) if intra_dists else 0.0
    return {
        "sim_mat": sim_mat,
        "centroids": c_mat,
        "inter_class_cos_sim": inter_sim,
        "inter_class_cos_dist": inter_dist,
        "intra_class_cos_dist": intra_dist,
        "separation_ratio": inter_dist / max(intra_dist, 1e-6),
    }


def summarize_avex_leaderboard(
    bench_df: pd.DataFrame,
    *,
    include_extra_cols: bool = True,
) -> pd.DataFrame:
    """Compute a standardized macro-averaged AVEX leaderboard DataFrame from per-pair rows.

    Always includes `model_name`, (optional `codec`), `sp_acc`, `ct_acc`, `joint_acc`,
    `macro_joint_f1`, `mean_sp_prob`, `mean_ct_prob`, `mean_joint_prob`, `sp_entropy`,
    and `ct_entropy`, plus optional model-level extras (`latent_diversity`, `z_norm_std`,
    `rms_db`, `silence_rate`, `sec_per_clip`) when present.
    """
    extra_candidates = [
        "latent_diversity",
        "z_norm_std",
        "rms_db",
        "silence_rate",
        "sec_per_clip",
    ]
    has_codec = "codec" in bench_df.columns
    rows: List[Dict[str, Any]] = []

    for m_name, grp in bench_df.groupby("model_name", sort=False):
        y_true_j = [f"{r.sp_tgt}_{r.ct_tgt}" for r in grp.itertuples() for _ in r.sp_preds]
        y_pred_j = [f"{s}_{c}" for r in grp.itertuples() for s, c in zip(r.sp_preds, r.ct_preds)]
        active_keys = sorted(set(y_true_j))
        macro_f1 = (
            float(f1_score(y_true_j, y_pred_j, labels=active_keys, average="macro", zero_division=0))
            if active_keys
            else float("nan")
        )

        rec: Dict[str, Any] = {"model_name": m_name}
        if has_codec:
            rec["codec"] = str(grp["codec"].iloc[0])
        rec.update(
            {
                "sp_acc": round(float(grp["sp_acc"].mean()), 3),
                "ct_acc": round(float(grp["ct_acc"].mean()), 3),
                "joint_acc": round(float(grp["joint_acc"].mean()), 3),
                "macro_joint_f1": round(macro_f1, 3),
                "mean_sp_prob": round(float(grp["mean_sp_prob"].mean()), 3),
                "mean_ct_prob": round(float(grp["mean_ct_prob"].mean()), 3),
                "mean_joint_prob": round(float(grp["mean_joint_prob"].mean()), 3),
                "sp_entropy": round(float(grp["sp_entropy"].mean()), 3),
                "ct_entropy": round(float(grp["ct_entropy"].mean()), 3),
            }
        )
        if include_extra_cols:
            for col in extra_candidates:
                if col in grp.columns and grp[col].notna().any():
                    rec[col] = round(float(grp[col].mean()), 3)
        rows.append(rec)

    return pd.DataFrame(rows)


def summarize_probe_predictions(
    name: str,
    df_meta: pd.DataFrame,
    preds: Mapping[str, Tuple[np.ndarray, np.ndarray, List[str]]],
    active_pairs: Sequence[Tuple[str, str]],
    *,
    prefix: str = "perch_",
) -> Dict[str, Any]:
    """Summarize `(species, calltype)` predictions for one model into a standardized dict."""
    meta = df_meta.reset_index(drop=True)
    sp_probs, sp_pred, _ = preds["species"]
    ct_probs, ct_pred, _ = preds["calltype"]

    pair_rows: List[Dict[str, float]] = []
    y_true_j: List[str] = []
    y_pred_j: List[str] = []
    for sp, ct in active_pairs:
        idx = meta.index[(meta["species"] == sp) & (meta["calltype"] == ct)].to_numpy()
        if len(idx) == 0:
            continue
        sp_tgt = int(label_to_id(sp, "species"))
        ct_tgt = int(label_to_id(ct, "calltype"))
        sp_p, ct_p = sp_probs[idx, sp_tgt], ct_probs[idx, ct_tgt]
        pair_rows.append(
            {
                "sp_acc": float(np.mean(sp_pred[idx] == sp_tgt)),
                "ct_acc": float(np.mean(ct_pred[idx] == ct_tgt)),
                "joint_acc": float(np.mean((sp_pred[idx] == sp_tgt) & (ct_pred[idx] == ct_tgt))),
                "mean_joint_prob": float(np.mean(sp_p * ct_p)),
            }
        )
        y_true_j.extend([f"{sp_tgt}_{ct_tgt}"] * len(idx))
        y_pred_j.extend([f"{s}_{c}" for s, c in zip(sp_pred[idx], ct_pred[idx])])

    pdf = pd.DataFrame(pair_rows)
    active_keys = sorted(set(y_true_j))
    macro_f1 = (
        float(f1_score(y_true_j, y_pred_j, labels=active_keys, average="macro", zero_division=0))
        if active_keys
        else float("nan")
    )
    return {
        "model_name": name,
        f"{prefix}sp_acc": round(float(pdf["sp_acc"].mean()), 3),
        f"{prefix}ct_acc": round(float(pdf["ct_acc"].mean()), 3),
        f"{prefix}joint_acc": round(float(pdf["joint_acc"].mean()), 3),
        f"{prefix}macro_joint_f1": round(macro_f1, 3),
        f"{prefix}mean_joint_prob": round(float(pdf["mean_joint_prob"].mean()), 3),
    }


def evaluate_model_suite(
    model_names: Sequence[str],
    *,
    real_eval_embs: np.ndarray,
    real_train_embs: np.ndarray,
    real_eval_pair_labels: Sequence[str],
    gen_embs_by_model: Mapping[str, np.ndarray],
    gen_pair_labels_by_model: Mapping[str, Sequence[str]],
    pair_names: Sequence[str],
    real_label: str = "Real (val)",
    real_eval_paths: Optional[Sequence[Path]] = None,
    gen_audio_by_model: Optional[Mapping[str, Any]] = None,
    requested_durations_by_model: Optional[Mapping[str, Any]] = None,
    native_sr_by_model: Optional[Mapping[str, int]] = None,
    k_nn: int = 5,
    n_bins: int = 12,
    copy_threshold: float = 0.95,
    hf_cutoff_hz: float = 8000.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute an identical per-model metrics dictionary + DataFrames across all notebooks.

    Returns a dictionary containing:
        - `per_model`: `dict[model_name, dict]` with identical nested sections
          `("distribution", "separation", "memorization", "acoustics")` for every model.
        - `dist_df`: Distribution, diversity & class-separation DataFrame.
        - `mem_df`: Memorization & generalization DataFrame.
        - `mem_details`: Per-model memorization dicts with per-sample distance arrays.
        - `sep_results`: `dict[name, dict]` for `real_label` + every model (heatmaps & PCA).
        - `sep_df`: Class separation summary DataFrame (`real_label` + every model).
        - `ac_w1_df`: Full-band acoustic Wasserstein-1 drift DataFrame (or `None`).
        - `ac_means_df`: Physical mean acoustic features DataFrame (or `None`).
        - `ac_raw`: Per-model raw `acoustic_feature_distances` dicts.
    """
    real_sep = compute_class_separation(real_eval_embs, real_eval_pair_labels, pair_names)
    sep_results: Dict[str, Dict[str, Any]] = {real_label: real_sep}
    sep_rows: List[Dict[str, Any]] = [
        {
            "model_name": real_label,
            "inter_class_cos_sim": round(real_sep["inter_class_cos_sim"], 3),
            "inter_class_cos_dist": round(real_sep["inter_class_cos_dist"], 3),
            "intra_class_cos_dist": round(real_sep["intra_class_cos_dist"], 3),
            "separation_ratio": round(real_sep["separation_ratio"], 2),
        }
    ]

    per_model: Dict[str, Dict[str, Any]] = {}
    dist_rows: List[Dict[str, Any]] = []
    mem_rows: List[Dict[str, Any]] = []
    mem_details: Dict[str, Dict[str, Any]] = {}
    ac_w1_rows: List[Dict[str, Any]] = []
    ac_raw: Dict[str, Dict[str, float]] = {}

    for m_name in model_names:
        g_embs = gen_embs_by_model[m_name]
        dm = distribution_metrics(real_eval_embs, g_embs, k=k_nn, metric="cosine", normalize=True)
        cm = cosine_similarity_metrics(real_eval_embs, g_embs)
        nj = ndb_and_jsd(real_eval_embs, g_embs, n_bins=n_bins, normalize=True, random_state=seed)
        st = compute_class_separation(g_embs, gen_pair_labels_by_model[m_name], pair_names)
        mm = memorization_metrics(
            real_train_embs,
            real_eval_embs,
            g_embs,
            copy_threshold=copy_threshold,
            return_per_sample=True,
        )

        sep_results[m_name] = st
        mem_details[m_name] = mm

        dist_entry = {
            "model_name": m_name,
            "fd_cos": round(dm["fd"], 4),
            "mmd_cos": round(dm["mmd"], 5),
            "precision": round(dm["precision"], 3),
            "recall": round(dm["recall"], 3),
            "density": round(dm["density"], 3),
            "coverage": round(dm["coverage"], 3),
            "ndb_over_k": round(nj["ndb_over_k"], 3),
            "jsd": round(nj["jsd"], 4),
            "gen_div": round(cm["gen_pairwise_cos_dist"], 3),
            "real_div": round(cm["real_pairwise_cos_dist"], 3),
            "inter_cos_sim": round(st["inter_class_cos_sim"], 3),
            "intra_cos_dist": round(st["intra_class_cos_dist"], 3),
            "sep_ratio": round(st["separation_ratio"], 2),
        }
        dist_rows.append(dist_entry)

        sep_rows.append(
            {
                "model_name": m_name,
                "inter_class_cos_sim": round(st["inter_class_cos_sim"], 3),
                "inter_class_cos_dist": round(st["inter_class_cos_dist"], 3),
                "intra_class_cos_dist": round(st["intra_class_cos_dist"], 3),
                "separation_ratio": round(st["separation_ratio"], 2),
            }
        )

        mem_entry = {
            "model_name": m_name,
            "mean_d_train": round(mm["mean_d_train"], 4),
            "mean_d_test": round(mm["mean_d_test"], 4),
            "gen_gap": round(mm["gen_gap"], 4),
            "dist_ratio": round(mm["dist_ratio"], 3),
            "train_closer_frac": round(mm["train_closer_frac"], 3),
            "copy_rate": round(mm["copy_rate"], 3),
            "p95_train_sim": round(mm["p95_train_sim"], 3),
            "max_train_sim": round(mm["max_train_sim"], 3),
        }
        mem_rows.append(mem_entry)

        ac_entry: Optional[Dict[str, Any]] = None
        if real_eval_paths is not None and gen_audio_by_model is not None and m_name in gen_audio_by_model:
            req_d = (
                requested_durations_by_model.get(m_name)
                if requested_durations_by_model is not None
                else None
            )
            ac = acoustic_feature_distances(
                real_eval_paths,
                gen_audio_by_model[m_name],
                hf_cutoff_hz=hf_cutoff_hz,
                requested_duration=req_d,
            )
            ac_raw[m_name] = ac
            ac_entry = {"model_name": m_name}
            if native_sr_by_model is not None and m_name in native_sr_by_model:
                ac_entry["native_sr_hz"] = int(native_sr_by_model[m_name])
            ac_entry["duration_mae_s"] = round(ac["duration_mae_s"], 3) if "duration_mae_s" in ac else np.nan
            for k in ACOUSTIC_FEATURE_KEYS:
                ac_entry[f"w1_{k}"] = round(ac[f"w1_{k}"], 4)
            ac_w1_rows.append(ac_entry)

        per_model[m_name] = {
            "distribution": {k: v for k, v in dist_entry.items() if k != "model_name"},
            "separation": {
                "inter_class_cos_sim": round(st["inter_class_cos_sim"], 3),
                "inter_class_cos_dist": round(st["inter_class_cos_dist"], 3),
                "intra_class_cos_dist": round(st["intra_class_cos_dist"], 3),
                "separation_ratio": round(st["separation_ratio"], 2),
            },
            "memorization": {k: v for k, v in mem_entry.items() if k != "model_name"},
            "acoustics": (
                {k: v for k, v in ac_entry.items() if k != "model_name"} if ac_entry is not None else {}
            ),
        }

    ac_w1_df = pd.DataFrame(ac_w1_rows) if ac_w1_rows else None
    ac_means_df = None
    if ac_raw:
        first_m = next(iter(ac_raw))
        means_tbl = {
            real_label: {k: round(ac_raw[first_m][f"real_mean_{k}"], 4) for k in ACOUSTIC_FEATURE_KEYS}
        }
        for m_name, ac in ac_raw.items():
            means_tbl[m_name] = {k: round(ac[f"gen_mean_{k}"], 4) for k in ACOUSTIC_FEATURE_KEYS}
        ac_means_df = pd.DataFrame(means_tbl).T

    return {
        "per_model": per_model,
        "dist_df": pd.DataFrame(dist_rows),
        "mem_df": pd.DataFrame(mem_rows),
        "mem_details": mem_details,
        "sep_results": sep_results,
        "sep_df": pd.DataFrame(sep_rows),
        "ac_w1_df": ac_w1_df,
        "ac_means_df": ac_means_df,
        "ac_raw": ac_raw,
    }


def evaluate_perch_suite(
    model_names: Sequence[str],
    *,
    real_eval_perch: np.ndarray,
    real_train_perch: np.ndarray,
    real_eval_df: pd.DataFrame,
    real_train_df: pd.DataFrame,
    model_meta_dfs: Mapping[str, pd.DataFrame],
    gen_perch_by_model: Mapping[str, np.ndarray],
    real_eval_pair_labels: Sequence[str],
    gen_pair_labels_by_model: Mapping[str, Sequence[str]],
    active_pairs: Sequence[Tuple[str, str]],
    pair_names: Sequence[str],
    real_label: str = "Real (val)",
    k_nn: int = 5,
    n_bins: int = 20,
    pca_dim: int = 64,
    copy_threshold: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run the standardized Google Perch 2.0 (32 kHz, 1536-d) cross-encoder evaluation suite."""
    probes = fit_perch_probes(
        real_train_perch,
        real_train_df["species"].tolist(),
        real_train_df["calltype"].tolist(),
        random_state=seed,
    )
    real_preds = predict_perch_probes(real_eval_perch, probes)
    preds_by_model = {m: predict_perch_probes(gen_perch_by_model[m], probes) for m in model_names}

    lb_rows = [summarize_probe_predictions(real_label, real_eval_df, real_preds, active_pairs)]
    for m_name in model_names:
        lb_rows.append(
            summarize_probe_predictions(m_name, model_meta_dfs[m_name], preds_by_model[m_name], active_pairs)
        )

    eff_pca = min(
        int(pca_dim),
        real_train_perch.shape[0] - 1,
        real_eval_perch.shape[0] - 1,
        real_eval_perch.shape[1],
    )
    perch_pca = PCA(n_components=eff_pca, random_state=seed).fit(l2_normalize_rows(real_train_perch))
    real_eval_pca = perch_pca.transform(l2_normalize_rows(real_eval_perch))
    real_sep = compute_class_separation(real_eval_perch, real_eval_pair_labels, pair_names)

    sep_results: Dict[str, Dict[str, Any]] = {real_label: real_sep}
    dist_rows: List[Dict[str, Any]] = []
    mem_rows: List[Dict[str, Any]] = []
    mem_details: Dict[str, Dict[str, Any]] = {}
    per_model: Dict[str, Dict[str, Any]] = {}

    lb_by_name = {r["model_name"]: r for r in lb_rows}

    for m_name in model_names:
        g_p = gen_perch_by_model[m_name]
        dm_full = distribution_metrics(real_eval_perch, g_p, k=k_nn, metric="cosine", normalize=True)
        dm_pca = distribution_metrics(
            real_eval_pca,
            perch_pca.transform(l2_normalize_rows(g_p)),
            k=k_nn,
            metric="euclidean",
            normalize=False,
        )
        nj_p = ndb_and_jsd(real_eval_perch, g_p, n_bins=n_bins, normalize=True, random_state=seed)
        sep_p = compute_class_separation(g_p, gen_pair_labels_by_model[m_name], pair_names)
        mm_p = memorization_metrics(
            real_train_perch,
            real_eval_perch,
            g_p,
            copy_threshold=copy_threshold,
            return_per_sample=True,
        )

        sep_results[m_name] = sep_p
        mem_details[m_name] = mm_p

        d_row = {
            "model_name": m_name,
            "perch_fd_pca64": round(dm_pca["fd"], 4),
            "perch_mmd_cos": round(dm_full["mmd"], 4),
            "perch_precision": round(dm_full["precision"], 3),
            "perch_recall": round(dm_full["recall"], 3),
            "perch_coverage": round(dm_full["coverage"], 3),
            "perch_jsd": round(nj_p["jsd"], 3),
            "perch_ndb_over_k": round(nj_p["ndb_over_k"], 3),
            "perch_sep_ratio": round(sep_p["separation_ratio"], 3),
            "real_perch_sep_ratio": round(real_sep["separation_ratio"], 3),
        }
        dist_rows.append(d_row)

        m_row = {
            "model_name": m_name,
            "perch_mean_d_train": round(mm_p["mean_d_train"], 4),
            "perch_mean_d_test": round(mm_p["mean_d_test"], 4),
            "perch_gen_gap": round(mm_p["gen_gap"], 4),
            "perch_dist_ratio": round(mm_p["dist_ratio"], 3),
            "perch_copy_rate": round(mm_p["copy_rate"], 3),
            "perch_max_train_sim": round(mm_p["max_train_sim"], 3),
        }
        mem_rows.append(m_row)

        per_model[m_name] = {
            "probe": {k: v for k, v in lb_by_name[m_name].items() if k != "model_name"},
            "distribution": {k: v for k, v in d_row.items() if k != "model_name"},
            "memorization": {k: v for k, v in m_row.items() if k != "model_name"},
        }

    return {
        "per_model": per_model,
        "lb_df": pd.DataFrame(lb_rows),
        "dist_df": pd.DataFrame(dist_rows),
        "mem_df": pd.DataFrame(mem_rows),
        "mem_details": mem_details,
        "sep_results": sep_results,
        "probes": probes,
        "real_preds": real_preds,
        "preds_by_model": preds_by_model,
    }


def build_master_scorecard(
    avex_lb_df: pd.DataFrame,
    dist_df: pd.DataFrame,
    mem_df: pd.DataFrame,
    ac_w1_df: Optional[pd.DataFrame] = None,
    *,
    perch_res: Optional[Mapping[str, Any]] = None,
    model_names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Consolidate headline AVEX, distribution, memorization, acoustic & Perch metrics."""
    if model_names is not None:
        base_df = avex_lb_df[avex_lb_df["model_name"].isin(model_names)].copy()
    else:
        base_df = avex_lb_df[~avex_lb_df["model_name"].str.startswith("Real (")].copy()

    avex_cols = [
        c
        for c in ("model_name", "codec", "sp_acc", "ct_acc", "joint_acc", "macro_joint_f1", "mean_joint_prob")
        if c in base_df.columns
    ]
    dist_cols = [
        c
        for c in ("model_name", "fd_cos", "mmd_cos", "precision", "recall", "coverage", "jsd", "sep_ratio")
        if c in dist_df.columns
    ]
    mem_cols = [c for c in ("model_name", "gen_gap", "dist_ratio", "copy_rate") if c in mem_df.columns]

    master = (
        base_df[avex_cols]
        .merge(dist_df[dist_cols], on="model_name", how="left")
        .merge(mem_df[mem_cols], on="model_name", how="left")
    )

    if ac_w1_df is not None and not ac_w1_df.empty:
        ac_cols = [
            c
            for c in ("model_name", "native_sr_hz", "w1_spectral_flatness", "w1_hf_energy_ratio", "duration_mae_s")
            if c in ac_w1_df.columns
        ]
        master = master.merge(ac_w1_df[ac_cols], on="model_name", how="left")

    if perch_res is not None:
        p_lb = perch_res.get("lb_df")
        p_dist = perch_res.get("dist_df")
        p_mem = perch_res.get("mem_df")
        if p_lb is not None:
            master = master.merge(p_lb[["model_name", "perch_joint_acc"]], on="model_name", how="left")
        if p_dist is not None:
            master = master.merge(
                p_dist[["model_name", "perch_mmd_cos", "perch_coverage"]], on="model_name", how="left"
            )
        if p_mem is not None:
            master = master.merge(p_mem[["model_name", "perch_gen_gap"]], on="model_name", how="left")

    return master


# ---------------------------------------------------------------------------
# 3. Unified & layout-optimized plotting functions
# ---------------------------------------------------------------------------


def plot_per_pair_joint_accuracy(
    bench_df: pd.DataFrame,
    *,
    title: str = "Per-Pair Joint Accuracy vs. Real Ceiling",
    metric: str = "joint_acc",
    xlabel: str = "AVEX Joint Accuracy (Species & Calltype Both Correct)",
    palette: Optional[Mapping[str, Any]] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """Grouped horizontal bar chart of per-pair Joint Accuracy across Real + all models."""
    pivot_j = bench_df.assign(pair=bench_df["species"] + " / " + bench_df["calltype"]).pivot(
        index="pair", columns="model_name", values=metric
    )
    model_order = list(bench_df["model_name"].drop_duplicates())
    pivot_j = pivot_j.reindex(columns=model_order)
    colors = palette if palette is not None else build_model_palette(model_order)

    n_models = len(model_order)
    n_pairs = len(pivot_j)
    y = np.arange(n_pairs)
    bar_h = 0.82 / max(1, n_models)
    fig_h = max(5.4, (0.48 + 0.08 * min(n_models, 14)) * n_pairs + 1.4)

    fig, ax = plt.subplots(figsize=(12.5, fig_h))
    for i, col in enumerate(model_order):
        offset = (i - (n_models - 1) / 2.0) * bar_h
        ax.barh(
            y + offset,
            pivot_j[col].fillna(0.0),
            height=bar_h * 0.92,
            label=col,
            color=colors[col],
        )

    ax.set_yticks(y)
    ax.set_yticklabels(pivot_j.index, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.06)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    _place_legend(ax, n_models, loc="lower right", fontsize=8.5, outside_threshold=5)
    plt.tight_layout()
    return _finalize_figure(fig, show=show)


def plot_confusion_matrices(
    bench_df: pd.DataFrame,
    *,
    gen_models: Optional[Sequence[str]] = None,
    max_cols: int = 4,
    predicted_label: str = "AVEX Predicted",
    show: bool = True,
) -> Optional[List[plt.Figure]]:
    """Row-normalized Species & Calltype confusion matrices, auto-wrapped into legible rows."""
    if gen_models is None:
        if "codec" in bench_df.columns:
            gen_only = bench_df[bench_df["codec"] != "real"]
            models = list(gen_only["model_name"].drop_duplicates())
        else:
            models = [m for m in bench_df["model_name"].drop_duplicates() if not str(m).startswith("Real (")]
    else:
        models = list(gen_models)

    if not models:
        return []

    chunk_size = max(1, int(max_cols))
    figs: List[plt.Figure] = []

    for start in range(0, len(models), chunk_size):
        chunk = models[start : start + chunk_size]
        n_cols = len(chunk)
        fig, axes = plt.subplots(2, n_cols, figsize=(4.5 * n_cols, 8.2), squeeze=False)
        for col_idx, m_name in enumerate(chunk):
            sub = bench_df[bench_df["model_name"] == m_name]
            sp_t = [r.sp_tgt for r in sub.itertuples() for _ in r.sp_preds]
            sp_p = [x for r in sub.itertuples() for x in r.sp_preds]
            ct_t = [r.ct_tgt for r in sub.itertuples() for _ in r.ct_preds]
            ct_p = [x for r in sub.itertuples() for x in r.ct_preds]

            for row_idx, (yt, yp, names, task_title) in enumerate(
                [(sp_t, sp_p, CLASSES, "Species"), (ct_t, ct_p, CALL_TYPES, "Calltype")]
            ):
                cm = confusion_matrix(yt, yp, labels=list(range(len(names))))
                cm_norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
                ax = axes[row_idx, col_idx]
                ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
                ax.set_xticks(range(len(names)))
                ax.set_yticks(range(len(names)))
                ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
                ax.set_yticklabels(names if col_idx == 0 else [], fontsize=8)
                ax.set_xlabel(predicted_label, fontsize=8.5)
                if col_idx == 0:
                    ax.set_ylabel("Conditioned Target", fontsize=8.5)
                ax.set_title(f"{m_name}\n{task_title} Confusion (row-norm)", fontsize=9)
                ax.grid(False)
                for r_i in range(len(names)):
                    for c_j in range(len(names)):
                        if cm[r_i, c_j] > 0:
                            ax.text(
                                c_j,
                                r_i,
                                f"{cm_norm[r_i, c_j]:.2f}\n({cm[r_i, c_j]})",
                                ha="center",
                                va="center",
                                fontsize=7.2,
                                color="white" if cm_norm[r_i, c_j] > 0.55 else "black",
                            )
        plt.tight_layout()
        if show:
            plt.show()
            plt.close(fig)
        else:
            figs.append(fig)

    return None if show else figs


def plot_distribution_and_fidelity(
    dist_df: pd.DataFrame,
    *,
    model_order: Optional[Sequence[str]] = None,
    palette: Optional[Mapping[str, Any]] = None,
    title_prefix: str = "AVEX",
    show: bool = True,
) -> Optional[plt.Figure]:
    """2-panel Distribution Shift (`FD_cos`, `MMD_cos x10`, `JSD`, `NDB/K`) & Manifold Fidelity/Diversity."""
    m_list = list(model_order) if model_order is not None else list(dist_df["model_name"])
    colors = palette if palette is not None else build_model_palette(m_list)
    d_idx = dist_df.set_index("model_name")
    w = 0.78 / max(1, len(m_list))

    fig_w = max(14.0, 12.0 + 0.35 * len(m_list))
    fig, axes = plt.subplots(1, 2, figsize=(fig_w, 4.6))

    dist_specs = [
        ("FD_cos", "fd_cos", 1.0),
        ("MMD_cos (x10)", "mmd_cos", 10.0),
        ("JSD", "jsd", 1.0),
        ("NDB/K", "ndb_over_k", 1.0),
    ]
    x0 = np.arange(len(dist_specs))
    for i, m in enumerate(m_list):
        vals = [float(d_idx.loc[m, col]) * mult for _, col, mult in dist_specs]
        axes[0].bar(
            x0 + (i - (len(m_list) - 1) / 2.0) * w,
            vals,
            width=w,
            label=m,
            color=colors[m],
            alpha=0.9,
        )
    axes[0].set_xticks(x0)
    axes[0].set_xticklabels([lbl for lbl, _, _ in dist_specs])
    axes[0].set_ylabel("Distance / Divergence (lower is better)")
    axes[0].set_title(f"{title_prefix} Distribution Shift")

    fid_cols = ["precision", "recall", "coverage"]
    x1 = np.arange(len(fid_cols))
    for i, m in enumerate(m_list):
        vals = [float(d_idx.loc[m, c]) for c in fid_cols]
        axes[1].bar(
            x1 + (i - (len(m_list) - 1) / 2.0) * w,
            vals,
            width=w,
            label=m,
            color=colors[m],
            alpha=0.9,
        )
    axes[1].set_xticks(x1)
    axes[1].set_xticklabels([c.title() for c in fid_cols])
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("Score (higher is better)")
    axes[1].set_title("Manifold Fidelity & Diversity")

    handles, labels = axes[0].get_legend_handles_labels()
    ncol = min(4, max(1, len(m_list)))
    n_leg_rows = math.ceil(len(m_list) / ncol)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=ncol,
        fontsize=8.2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.04 * n_leg_rows - 0.02),
    )
    plt.tight_layout()
    return _finalize_figure(fig, show=show)


def plot_class_separation_heatmaps(
    sep_results: Mapping[str, Mapping[str, Any]],
    pair_names: Sequence[str],
    *,
    model_order: Optional[Sequence[str]] = None,
    max_cols: int = 4,
    suptitle: str = "Cross-Class Centroid Cosine Similarity (Uniformly Bright = Conditioning Collapse)",
    show: bool = True,
) -> Optional[plt.Figure]:
    """10x10 cross-class centroid cosine similarity heatmaps, auto-wrapped into a clean grid."""
    names = list(model_order) if model_order is not None else list(sep_results.keys())
    n_panels = len(names)
    n_cols = min(max(1, int(max_cols)), n_panels)
    n_rows = math.ceil(n_panels / n_cols)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.4 * n_cols + 0.6, 4.2 * n_rows),
        squeeze=False,
    )
    im = None
    for idx, name in enumerate(names):
        r, c = divmod(idx, n_cols)
        ax = axes[r, c]
        mat = sep_results[name]["sim_mat"]
        im = ax.imshow(mat, cmap="magma", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(pair_names)))
        ax.set_yticks(range(len(pair_names)))
        ax.set_xticklabels(pair_names, rotation=55, ha="right", fontsize=7.0)
        ax.set_yticklabels(pair_names if c == 0 else [], fontsize=7.0)
        ax.set_title(
            f"{name}\noff-diag={sep_results[name]['inter_class_cos_sim']:.2f} | "
            f"sep={sep_results[name]['separation_ratio']:.2f}",
            fontsize=8.8,
        )
        ax.grid(False)
        for r_i in range(len(pair_names)):
            for c_j in range(len(pair_names)):
                val = mat[r_i, c_j]
                ax.text(
                    c_j,
                    r_i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=5.8,
                    color="black" if val > 0.65 else "white",
                )

    for idx in range(n_panels, n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        axes[r, c].axis("off")

    fig.suptitle(suptitle, fontsize=12, y=1.01)
    plt.tight_layout(rect=(0.0, 0.0, 0.94, 0.98))
    if im is not None:
        cbar_ax = fig.add_axes([0.95, 0.12, 0.015, 0.76])
        fig.colorbar(im, cax=cbar_ax, label="Cosine Similarity")
    return _finalize_figure(fig, show=show)


def plot_pca_projection(
    sep_entries: Sequence[Tuple[str, np.ndarray, Sequence[str]]],
    real_eval_embs: np.ndarray,
    real_centroids: np.ndarray,
    pair_names: Sequence[str],
    *,
    seed: int = 42,
    max_cols: int = 4,
    suptitle: str = "2D PCA Projection vs. Real Class Centroids (X) — Collapse & Spread Check",
    show: bool = True,
) -> Optional[plt.Figure]:
    """2D PCA projection fit on Real L2-normalized embeddings, auto-wrapped into a clean grid."""
    pca = PCA(n_components=2, random_state=seed).fit(l2_normalize_rows(real_eval_embs))
    real_c2d = pca.transform(real_centroids)
    pair_colors = {pn: plt.cm.tab10.colors[i % 10] for i, pn in enumerate(pair_names)}

    n_panels = len(sep_entries)
    n_cols = min(max(1, int(max_cols)), n_panels)
    n_rows = math.ceil(n_panels / n_cols)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.4 * n_cols, 4.1 * n_rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for idx, (name, embs, plbls) in enumerate(sep_entries):
        r, c = divmod(idx, n_cols)
        ax = axes[r, c]
        pts = pca.transform(l2_normalize_rows(embs))
        for i, pn in enumerate(pair_names):
            m_idx = [j for j, l in enumerate(plbls) if l == pn]
            if m_idx:
                ax.scatter(
                    pts[m_idx, 0],
                    pts[m_idx, 1],
                    s=24,
                    alpha=0.72,
                    color=pair_colors[pn],
                    label=pn if idx == 0 else None,
                )
            ax.scatter(
                real_c2d[i, 0],
                real_c2d[i, 1],
                marker="X",
                s=80,
                color=pair_colors[pn],
                edgecolors="black",
                linewidths=0.8,
                zorder=5,
            )
        ax.set_title(name, fontsize=9.2)
        if r == n_rows - 1:
            ax.set_xlabel(f"PC1 ({100.0 * pca.explained_variance_ratio_[0]:.1f}%)")
        if c == 0:
            ax.set_ylabel(f"PC2 ({100.0 * pca.explained_variance_ratio_[1]:.1f}%)")

    for idx in range(n_panels, n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        axes[r, c].axis("off")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(5, len(pair_names)),
        fontsize=8.0,
        frameon=False,
        bbox_to_anchor=(0.5, -0.05),
    )
    fig.suptitle(suptitle, fontsize=12, y=1.01)
    plt.tight_layout()
    return _finalize_figure(fig, show=show)


def plot_memorization_histograms(
    mem_details: Mapping[str, Mapping[str, Any]],
    *,
    eval_split: str = "val",
    model_order: Optional[Sequence[str]] = None,
    max_cols: int = 4,
    show: bool = True,
) -> Optional[plt.Figure]:
    """Per-model `d_train` vs. `d_eval` nearest-neighbor cosine distance histograms."""
    models = list(model_order) if model_order is not None else list(mem_details.keys())
    n_panels = len(models)
    n_cols = min(max(1, int(max_cols)), n_panels)
    n_rows = math.ceil(n_panels / n_cols)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.6 * n_cols, 3.6 * n_rows),
        sharex=True,
        squeeze=False,
    )
    for idx, m_name in enumerate(models):
        r, c = divmod(idx, n_cols)
        ax = axes[r, c]
        mm = mem_details[m_name]
        ax.hist(
            mm["d_train"],
            bins=20,
            alpha=0.65,
            color="#e53e3e",
            label=f"train (mean={mm['mean_d_train']:.3f})",
        )
        ax.hist(
            mm["d_test"],
            bins=20,
            alpha=0.60,
            color="#3182ce",
            label=f"{eval_split} (mean={mm['mean_d_test']:.3f})",
        )
        if r == n_rows - 1:
            ax.set_xlabel("NN Cosine Distance (1 - cos_sim)")
        if c == 0:
            ax.set_ylabel("Generated Clip Count")
        ax.set_title(
            f"{m_name}\ngap={mm['gen_gap']:+.3f} | ratio={mm['dist_ratio']:.2f} | copy={mm['copy_rate']:.2f}",
            fontsize=8.8,
        )
        ax.legend(fontsize=7.8)

    for idx in range(n_panels, n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        axes[r, c].axis("off")

    plt.tight_layout()
    return _finalize_figure(fig, show=show)


def plot_acoustic_drift(
    ac_raw: Mapping[str, Mapping[str, float]],
    *,
    real_label: str = "Real (val)",
    model_order: Optional[Sequence[str]] = None,
    palette: Optional[Mapping[str, Any]] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """2-panel Relative Full-Band Acoustic W1 Drift + Mean >8 kHz HF Energy (%)."""
    m_list = list(model_order) if model_order is not None else list(ac_raw.keys())
    all_names = [real_label] + m_list
    colors = palette if palette is not None else build_model_palette(all_names)
    first_m = m_list[0]

    fig_w = max(14.5, 11.5 + 0.45 * len(m_list))
    fig_h = max(4.6, 3.8 + 0.16 * len(m_list))
    fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h))

    y_c = np.arange(len(ACOUSTIC_FEATURE_KEYS))
    bh = 0.78 / max(1, len(m_list))
    for i, m_name in enumerate(m_list):
        ac = ac_raw[m_name]
        rel = [
            100.0 * ac[f"w1_{k}"] / max(abs(ac[f"real_mean_{k}"]), 1e-6)
            for k in ACOUSTIC_FEATURE_KEYS
        ]
        axes[0].barh(
            y_c + (i - (len(m_list) - 1) / 2.0) * bh,
            rel,
            height=bh * 0.92,
            label=m_name,
            color=colors[m_name],
            alpha=0.9,
        )
    axes[0].set_yticks(y_c)
    axes[0].set_yticklabels([ACOUSTIC_SHORT_LABELS[k] for k in ACOUSTIC_FEATURE_KEYS])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Relative W1 Drift (% of Real mean, lower is better)")
    axes[0].set_title("Full-Band Acoustic Distribution Drift")
    _place_legend(axes[0], len(m_list), loc="lower right", fontsize=8.0, outside_threshold=5)

    hf_names = [real_label] + m_list
    hf_vals = [100.0 * ac_raw[first_m]["real_mean_hf_energy_ratio"]] + [
        100.0 * ac_raw[m]["gen_mean_hf_energy_ratio"] for m in m_list
    ]
    bar_colors = [colors[n] for n in hf_names]
    bars = axes[1].bar(range(len(hf_names)), hf_vals, color=bar_colors, alpha=0.88)
    y_max = max(hf_vals) if hf_vals else 1.0
    for b in bars:
        axes[1].text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + max(0.1, 0.02 * y_max),
            f"{b.get_height():.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    axes[1].set_xticks(range(len(hf_names)))
    axes[1].set_xticklabels(hf_names, rotation=28 if len(hf_names) > 5 else 20, ha="right", fontsize=8.0)
    axes[1].set_ylabel("Mean Energy Above 8 kHz (%)")
    axes[1].set_ylim(0, y_max * 1.16 + 0.5)
    axes[1].set_title("High-Frequency Content (>8 kHz) by Model")

    plt.tight_layout()
    return _finalize_figure(fig, show=show)


def plot_cross_encoder_agreement(
    avex_lb_df: pd.DataFrame,
    perch_lb_df: pd.DataFrame,
    dist_df: pd.DataFrame,
    perch_dist_df: pd.DataFrame,
    *,
    real_label: str = "Real (val)",
    model_order: Optional[Sequence[str]] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """2-panel AVEX (16 kHz) vs. Perch 2.0 (32 kHz) Joint Accuracy and Cosine MMD agreement."""
    gen_list = list(model_order) if model_order is not None else list(dist_df["model_name"])
    cmp_models = [real_label] + gen_list

    av_j = avex_lb_df.set_index("model_name")["joint_acc"].reindex(cmp_models)
    pe_j = perch_lb_df.set_index("model_name")["perch_joint_acc"].reindex(cmp_models)
    av_mmd = dist_df.set_index("model_name")["mmd_cos"].reindex(gen_list)
    pe_mmd = perch_dist_df.set_index("model_name")["perch_mmd_cos"].reindex(gen_list)

    fig_w = max(14.5, 10.0 + 0.65 * len(cmp_models))
    rot = 30 if len(cmp_models) > 6 else 22
    fig, axes = plt.subplots(1, 2, figsize=(fig_w, 4.7))

    x = np.arange(len(cmp_models))
    axes[0].bar(x - 0.19, av_j.values, width=0.36, label="AVEX (16 kHz)", color="#3182ce")
    axes[0].bar(x + 0.19, pe_j.values, width=0.36, label="Perch 2.0 Probe (32 kHz)", color="#dd6b20")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cmp_models, rotation=rot, ha="right", fontsize=8.0)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Joint Accuracy (higher is better)")
    axes[0].set_title("Cross-Encoder Agreement: AVEX vs. Perch 2.0")
    axes[0].legend(fontsize=8.5)

    xg = np.arange(len(gen_list))
    axes[1].bar(xg - 0.19, av_mmd.values, width=0.36, label="AVEX MMD_cos (16 kHz)", color="#3182ce")
    axes[1].bar(xg + 0.19, pe_mmd.values, width=0.36, label="Perch 2.0 MMD_cos (32 kHz)", color="#dd6b20")
    axes[1].set_xticks(xg)
    axes[1].set_xticklabels(gen_list, rotation=rot, ha="right", fontsize=8.0)
    axes[1].set_ylabel("Cosine MMD^2 (lower is better)")
    axes[1].set_title("Distribution Shift: AVEX vs. Perch 2.0")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    return _finalize_figure(fig, show=show)


def plot_cfg_sweep(
    cfg_summary: pd.DataFrame,
    *,
    palette: Optional[Mapping[str, Any]] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """Plot symmetric CFG guidance sweep across 1 or more models (AVEX, z_norm_std, diversity)."""
    sym_df = cfg_summary[cfg_summary["cfg_species"] == cfg_summary["cfg_call"]].copy()
    has_model_col = "model_name" in sym_df.columns
    if not has_model_col:
        sym_df["model_name"] = "Model"
    models = list(sym_df["model_name"].drop_duplicates())
    colors = palette if palette is not None else build_model_palette(models)

    prob_col = "mean_joint_prob" if "mean_joint_prob" in sym_df.columns else "mean_joint_p"
    has_z_std = "z_norm_std" in sym_df.columns

    n_panels = 3 if has_z_std else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6.0 * n_panels, 4.5), squeeze=False)
    ax_list = axes[0]

    for m_name, grp in sym_df.groupby("model_name", sort=False):
        grp = grp.sort_values("cfg_species")
        c = colors[m_name]
        ax_list[0].plot(grp["cfg_species"], grp["joint_acc"], marker="o", linewidth=2, color=c, label=m_name)
        if prob_col in grp.columns:
            ax_list[0].plot(
                grp["cfg_species"],
                grp[prob_col],
                marker="s",
                linestyle="--",
                linewidth=1.3,
                color=c,
                alpha=0.65,
            )
        if has_z_std:
            ax_list[1].plot(grp["cfg_species"], grp["z_norm_std"], marker="o", linewidth=2, color=c, label=m_name)
        div_ax = ax_list[2] if has_z_std else ax_list[1]
        if "latent_diversity" in grp.columns:
            div_ax.plot(grp["cfg_species"], grp["latent_diversity"], marker="^", linewidth=2, color=c, label=m_name)

    ax_list[0].set_title("AVEX Joint Acc (solid) & Prob (dashed)")
    ax_list[0].set_xlabel("Symmetric CFG Scale")
    ax_list[0].set_ylabel("AVEX Score")
    ax_list[0].set_ylim(0, 1.05)

    if has_z_std:
        ax_list[1].axhline(1.0, color="#1a202c", linestyle="--", linewidth=1.1, alpha=0.7, label="target std = 1.0")
        ax_list[1].set_title("Latent Distribution Stability (z_norm std)")
        ax_list[1].set_xlabel("Symmetric CFG Scale")
        ax_list[1].set_ylabel("z_norm std")

    div_ax = ax_list[2] if has_z_std else ax_list[1]
    div_ax.set_title("Intra-Class Latent Diversity")
    div_ax.set_xlabel("Symmetric CFG Scale")
    div_ax.set_ylabel("Mean Pairwise Cosine Distance")

    handles, labels = ax_list[0].get_legend_handles_labels()
    if len(models) > 1:
        ncol = min(4, len(models))
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=ncol,
            fontsize=8.2,
            frameon=False,
            bbox_to_anchor=(0.5, -0.06 * math.ceil(len(models) / ncol)),
        )
    else:
        for ax in ax_list:
            ax.legend(fontsize=8.5)

    plt.tight_layout()
    return _finalize_figure(fig, show=show)


def plot_solver_steps_sweep(
    steps_summary: pd.DataFrame,
    *,
    weights_filter: Optional[str] = "ema",
    palette: Optional[Mapping[str, Any]] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """2-panel ODE Solver efficiency (Joint Acc vs. NFE & Mean Joint Prob vs. Latency)."""
    df = steps_summary.copy()
    if weights_filter is not None and "weights" in df.columns:
        sub = df[df["weights"] == weights_filter]
        if not sub.empty:
            df = sub
    if "model_name" not in df.columns:
        df["model_name"] = "Model"

    models = list(df["model_name"].drop_duplicates())
    colors = palette if palette is not None else build_model_palette(models)
    prob_col = "mean_joint_prob" if "mean_joint_prob" in df.columns else "mean_joint_p"
    solver_styles = {"euler": "-", "midpoint": "--", "heun": ":"}

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.5))
    for (m_name, slv), grp in df.groupby(["model_name", "solver"], sort=False):
        grp = grp.sort_values("nfe")
        c = colors[m_name]
        ls = solver_styles.get(str(slv), "-")
        lbl = str(slv) if len(models) == 1 else f"{m_name} ({slv})"
        axes[0].plot(grp["nfe"], grp["joint_acc"], marker="o", linewidth=2, linestyle=ls, color=c, label=lbl)
        axes[1].plot(
            grp["sec_per_clip"],
            grp[prob_col],
            marker="s",
            linewidth=1.8,
            linestyle=ls,
            color=c,
            label=lbl,
        )

    axes[0].set_xlabel("Number of Function Evaluations (NFE)")
    axes[0].set_ylabel("AVEX Joint Accuracy")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Solver Efficiency: Joint Acc vs. NFE")
    _place_legend(axes[0], len(models) * max(1, df["solver"].nunique()), fontsize=8.2, outside_threshold=6)

    axes[1].set_xlabel("Latency (Seconds / Clip)")
    axes[1].set_ylabel("AVEX Mean Joint Prob")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Quality-Latency Pareto Frontier")
    _place_legend(axes[1], len(models) * max(1, df["solver"].nunique()), fontsize=8.2, outside_threshold=6)

    plt.tight_layout()
    return _finalize_figure(fig, show=show)
