"""
Core Statistical & Machine Learning Experiments Pipeline (Auralis-VFS v2.0 on SVD)
==================================================================================
Executes the three primary empirical investigations for the Journal of Voice study:

1. Experiment 1 — Electroglottographic (EGG) Physiological Grounding & Probing:
   - Quantifies the Phonatory Task Manifold Shift in Auralis-VFS v1.0 (connected speech
     vs. sustained vowels) and validates Task-Conditioned Centroid Calibration (C_h^(t)).
   - Evaluates physiological EGG glottal contact mechanics (CQ, OQ, CQP, SQ_EGG, R_dEGG,
     dEGG_norm, Jitter_EGG, Shimmer_EGG) across all 5 clinical cohorts.
   - Fits cross-validated subspace probes (Ridge / PLS / CCA) and partial correlations
     (controlling for sex, age, and F0) mapping 192-D ECAPA-TDNN-VHE embeddings to
     simultaneous 50 kHz EGG biomechanics.

2. Experiment 2 — Within-Speaker Dynamic Pitch-Loading Stress Calibration (PSI):
   - Computes within-speaker modal-anchored pitch-loading trajectories across Low (a_l),
     Modal (a_n), High (a_h), Rising-Falling Glissando (a_lhl), and Connected Speech (phrase).
   - Evaluates the Calibrated Phonatory Stress Index (PSI) and demonstrates how dynamic
     pitch loading unmasks latent biomechanical dysfunction across laryngeal pathologies.

3. Experiment 3 — Cross-Modal Physiological Distillation (Auralis-VFS v2.0 / Virtual EGG):
   - Under strict 5-fold speaker-independent cross-validation (StratifiedGroupKFold),
     trains a cross-modal distillation head to predict Virtual EGG biomarkers purely from
     microphone audio signals.
   - Benchmarks 6 progressive acoustic-only models (M1-M6) against the Physical EGG
     Hardware Oracle across Binary Screening, 3-Class Etiological Grouping, 5-Class
     Differential Diagnosis, and Functional Subtype Differentiation (Hyperfunctional vs.
     Hypofunctional/Phonasthenia).
"""

import os
import json
import warnings
from typing import Tuple, List, Dict
import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    precision_recall_fscore_support,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
)

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

COHORT_ORDER = [
    "Healthy",
    "Hyperfunctional",
    "Hypofunctional_Phonasthenia",
    "Structural_Lesions",
    "RLN_Paralysis",
]

TASK_ORDER = ["a_n", "a_l", "a_h", "a_lhl", "phrase"]

EGG_COLS = [
    "egg_cq",
    "egg_oq",
    "egg_cqp_pct",
    "egg_cq_sd",
    "egg_sq",
    "egg_r_degg",
    "egg_degg_norm",
    "egg_f0_hz",
    "egg_jitter_pct",
    "egg_shimmer_pct",
]

ACOUSTIC_COLS = [
    "acoustic_cpps_db",
    "acoustic_f0_hz",
    "acoustic_f0_sd_hz",
    "acoustic_f0_range_st",
    "acoustic_jitter_pct",
    "acoustic_jitter_rap_pct",
    "acoustic_shimmer_pct",
    "acoustic_shimmer_apq3_pct",
    "acoustic_hnr_db",
    "acoustic_alpha_ratio_db",
    "acoustic_h1_h2_db",
]


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    if len(x) < 2 or len(y) < 2:
        return 0.0
    nx, ny = len(x), len(y)
    dof = nx + ny - 2
    pool_sd = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / dof)
    if pool_sd < 1e-12:
        return 0.0
    return float((np.mean(x) - np.mean(y)) / pool_sd)


def partial_corr(x: np.ndarray, y: np.ndarray, covars: np.ndarray) -> Tuple[float, float]:
    """Computes partial Pearson correlation between x and y controlling for covars."""
    mask = (~np.isnan(x)) & (~np.isnan(y)) & (~np.any(np.isnan(covars), axis=1))
    x_m, y_m, c_m = x[mask], y[mask], covars[mask]
    if len(x_m) < 10:
        return 0.0, 1.0
    X_design = np.column_stack([np.ones(len(x_m)), c_m])
    beta_x, _, _, _ = np.linalg.lstsq(X_design, x_m, rcond=None)
    beta_y, _, _, _ = np.linalg.lstsq(X_design, y_m, rcond=None)
    res_x = x_m - X_design @ beta_x
    res_y = y_m - X_design @ beta_y
    r, p = stats.pearsonr(res_x, res_y)
    return float(r), float(p)


def impute_group_medians(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    df_clean = df.copy()
    for c in cols:
        df_clean[c] = df_clean.groupby(["cohort", "task"])[c].transform(
            lambda s: s.fillna(s.median())
        )
        df_clean[c] = df_clean[c].fillna(df_clean[c].median())
    return df_clean


def run_all_experiments():
    csv_path = os.path.join(DATA_DIR, "svd_multimodal_features.csv")
    npz_path = os.path.join(DATA_DIR, "svd_vhe_embeddings.npz")

    df = pd.read_csv(csv_path)
    npz = np.load(npz_path, allow_pickle=True)
    embs = npz["embeddings"].astype(np.float64)
    # Ensure strict L2 normalization of all 192-D embeddings
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)

    df = impute_group_medians(df, EGG_COLS + ACOUSTIC_COLS)

    # =========================================================================
    # EXPERIMENT 1A: Task Manifold Shift & Task-Conditioned Centroid Calibration
    # =========================================================================
    print("Running Experiment 1A: Task Manifold Shift & Task-Conditioned Centroid Calibration...")
    healthy_mask = (df["cohort"] == "Healthy").values

    # Compute out-of-fold task-specific healthy centroids C_h^(t) and pathology centroids
    sgkf = StratifiedGroupKFold(n_splits=5)
    speaker_df = df.drop_duplicates("session_id")[["session_id", "speaker_id", "cohort", "sex", "age"]].reset_index(drop=True)

    fold_assignments = {}
    for fold_idx, (tr_idx, te_idx) in enumerate(
        sgkf.split(speaker_df, speaker_df["cohort"], speaker_df["speaker_id"])
    ):
        for sid in speaker_df.iloc[te_idx]["session_id"]:
            fold_assignments[sid] = fold_idx
    df["fold"] = df["session_id"].map(fold_assignments)

    # Compute task-conditioned healthy centroid score S_TC and multi-centroid mahalanobis/cosine features
    tc_cos_scores = np.zeros(len(df))
    tc_pathology_proj = np.zeros(len(df))

    for fold_idx in range(5):
        tr_mask = (df["fold"] != fold_idx).values
        te_mask = (df["fold"] == fold_idx).values
        for t in TASK_ORDER:
            t_mask = (df["task"] == t).values
            h_tr = tr_mask & healthy_mask & t_mask
            p_tr = tr_mask & (~healthy_mask) & t_mask

            c_h_t = np.mean(embs[h_tr], axis=0)
            c_h_t = c_h_t / (np.linalg.norm(c_h_t) + 1e-12)

            c_p_t = np.mean(embs[p_tr], axis=0)
            c_p_t = c_p_t / (np.linalg.norm(c_p_t) + 1e-12)

            axis_t = c_p_t - c_h_t
            axis_t = axis_t / (np.linalg.norm(axis_t) + 1e-12)

            te_t = te_mask & t_mask
            cos_sim = embs[te_t] @ c_h_t
            tc_cos_scores[te_t] = (1.0 - cos_sim) * 100.0
            tc_pathology_proj[te_t] = ((embs[te_t] - c_h_t) @ axis_t) * 100.0

    df["vhe_tc_fatigue_score"] = tc_cos_scores
    df["vhe_tc_axis_proj"] = tc_pathology_proj

    # Compare uncalibrated v1.0 score vs Task-Conditioned v2.0 score across tasks
    task_shift_summary = []
    for t in TASK_ORDER:
        sub = df[df["task"] == t]
        h_v1 = sub[sub["cohort"] == "Healthy"]["vhe_cos_fatigue_score"].values
        p_v1 = sub[sub["cohort"] != "Healthy"]["vhe_cos_fatigue_score"].values
        h_v2 = sub[sub["cohort"] == "Healthy"]["vhe_tc_fatigue_score"].values
        p_v2 = sub[sub["cohort"] != "Healthy"]["vhe_tc_fatigue_score"].values
        h_ax = sub[sub["cohort"] == "Healthy"]["vhe_tc_axis_proj"].values
        p_ax = sub[sub["cohort"] != "Healthy"]["vhe_tc_axis_proj"].values

        auc_v1 = roc_auc_score((sub["cohort"] != "Healthy").astype(int), sub["vhe_cos_fatigue_score"])
        if auc_v1 < 0.5:
            auc_v1 = 1.0 - auc_v1
        auc_v2 = roc_auc_score((sub["cohort"] != "Healthy").astype(int), sub["vhe_tc_axis_proj"])
        if auc_v2 < 0.5:
            auc_v2 = 1.0 - auc_v2

        task_shift_summary.append(
            {
                "task": t,
                "v1_healthy_mean": float(np.mean(h_v1)),
                "v1_healthy_sd": float(np.std(h_v1)),
                "v1_patho_mean": float(np.mean(p_v1)),
                "v1_patho_sd": float(np.std(p_v1)),
                "v1_cohens_d": cohens_d(p_v1, h_v1),
                "v1_auc": float(auc_v1),
                "v2_healthy_mean": float(np.mean(h_v2)),
                "v2_healthy_sd": float(np.std(h_v2)),
                "v2_patho_mean": float(np.mean(p_v2)),
                "v2_patho_sd": float(np.std(p_v2)),
                "v2_cohens_d": cohens_d(p_ax, h_ax),
                "v2_auc": float(auc_v2),
            }
        )
    pd.DataFrame(task_shift_summary).to_csv(
        os.path.join(RESULTS_DIR, "exp1a_task_manifold_shift.csv"), index=False
    )

    # =========================================================================
    # EXPERIMENT 1B: Physiological EGG Biomechanics Across Laryngeal Cohorts
    # =========================================================================
    print("Running Experiment 1B: Physiological EGG Biomechanics & Subspace Probing...")
    cohort_egg_rows = []
    modal_df = df[df["task"] == "a_n"].copy()
    for col in EGG_COLS + ["acoustic_cpps_db", "acoustic_jitter_pct", "acoustic_shimmer_pct", "acoustic_hnr_db", "vhe_tc_fatigue_score", "vhe_tc_axis_proj"]:
        groups_vals = [
            df[df["cohort"] == c][col].dropna().values for c in COHORT_ORDER
        ]
        f_stat, p_anova = stats.f_oneway(*groups_vals)
        kw_stat, p_kw = stats.kruskal(*groups_vals)
        row_stat = {
            "parameter": col,
            "anova_F": float(f_stat),
            "anova_p": float(p_anova),
            "kruskal_H": float(kw_stat),
            "kruskal_p": float(p_kw),
        }
        h_vals = df[df["cohort"] == "Healthy"][col].dropna().values
        for c in COHORT_ORDER:
            c_vals = df[df["cohort"] == c][col].dropna().values
            row_stat[f"{c}_mean"] = float(np.mean(c_vals))
            row_stat[f"{c}_sd"] = float(np.std(c_vals))
            row_stat[f"{c}_d_vs_healthy"] = cohens_d(c_vals, h_vals)
        # Also compute effect size between Hyperfunctional and Hypofunctional_Phonasthenia
        hyp_vals = df[df["cohort"] == "Hyperfunctional"][col].dropna().values
        hypo_vals = df[df["cohort"] == "Hypofunctional_Phonasthenia"][col].dropna().values
        rln_vals = df[df["cohort"] == "RLN_Paralysis"][col].dropna().values
        row_stat["d_hyper_vs_hypo"] = cohens_d(hyp_vals, hypo_vals)
        row_stat["d_hyper_vs_rln"] = cohens_d(hyp_vals, rln_vals)
        cohort_egg_rows.append(row_stat)

    pd.DataFrame(cohort_egg_rows).to_csv(
        os.path.join(RESULTS_DIR, "exp1b_cohort_egg_acoustics_table.csv"), index=False
    )

    # =========================================================================
    # EXPERIMENT 1C: Cross-Validated Probing & Partial Correlations (VHE -> EGG)
    # =========================================================================
    # For each EGG biomarker, fit a 5-fold speaker-independent Ridge probe from
    # (a) 192-D ECAPA-TDNN-VHE embeddings, (b) Classical Acoustics, and (c) Combined
    probing_rows = []
    covars = np.column_stack(
        [
            (df["sex"] == "M").astype(float).values,
            df["age"].astype(float).values,
            df["acoustic_f0_hz"].astype(float).values,
        ]
    )

    for egg_col in EGG_COLS:
        y_true = df[egg_col].values
        preds_vhe = np.zeros(len(df))
        preds_ac = np.zeros(len(df))
        preds_comb = np.zeros(len(df))

        X_ac = StandardScaler().fit_transform(df[ACOUSTIC_COLS].values)
        # Task one-hot encoding
        task_dummies = pd.get_dummies(df["task"], dtype=float).values
        X_vhe_full = np.hstack([embs, task_dummies])
        X_comb_full = np.hstack([embs, X_ac, task_dummies])

        for fold_idx in range(5):
            tr = (df["fold"] != fold_idx).values
            te = (df["fold"] == fold_idx).values

            sc_vhe = StandardScaler()
            X_tr_v = sc_vhe.fit_transform(X_vhe_full[tr])
            X_te_v = sc_vhe.transform(X_vhe_full[te])
            reg_v = RidgeCV(alphas=np.logspace(-1, 4, 25)).fit(X_tr_v, y_true[tr])
            preds_vhe[te] = reg_v.predict(X_te_v)

            sc_ac = StandardScaler()
            X_tr_a = sc_ac.fit_transform(np.hstack([X_ac[tr], task_dummies[tr]]))
            X_te_a = sc_ac.transform(np.hstack([X_ac[te], task_dummies[te]]))
            reg_a = RidgeCV(alphas=np.logspace(-1, 4, 25)).fit(X_tr_a, y_true[tr])
            preds_ac[te] = reg_a.predict(X_te_a)

            sc_c = StandardScaler()
            X_tr_c = sc_c.fit_transform(X_comb_full[tr])
            X_te_c = sc_c.transform(X_comb_full[te])
            reg_c = RidgeCV(alphas=np.logspace(-1, 4, 25)).fit(X_tr_c, y_true[tr])
            preds_comb[te] = reg_c.predict(X_te_c)

        r_vhe, p_vhe = stats.pearsonr(y_true, preds_vhe)
        r_ac, p_ac = stats.pearsonr(y_true, preds_ac)
        r_comb, p_comb = stats.pearsonr(y_true, preds_comb)
        pr_comb, pp_comb = partial_corr(y_true, preds_comb, covars)
        mae_comb = mean_absolute_error(y_true, preds_comb)

        df[f"virtual_{egg_col}"] = preds_comb

        probing_rows.append(
            {
                "egg_biomarker": egg_col,
                "r_vhe_only": float(r_vhe),
                "p_vhe_only": float(p_vhe),
                "r_acoustics_only": float(r_ac),
                "p_acoustics_only": float(p_ac),
                "r_virtual_egg_combined": float(r_comb),
                "p_virtual_egg_combined": float(p_comb),
                "partial_r_controlling_sex_age_f0": float(pr_comb),
                "partial_p": float(pp_comb),
                "mae_virtual_egg": float(mae_comb),
            }
        )

    pd.DataFrame(probing_rows).to_csv(
        os.path.join(RESULTS_DIR, "exp1c_virtual_egg_probing.csv"), index=False
    )

    # Canonical Correlation Analysis (CCA) between 192-D VHE space (PCA-20) and 10-D EGG Biomechanics
    pca_20 = PCA(n_components=20, random_state=42).fit_transform(StandardScaler().fit_transform(embs))
    Y_egg_std = StandardScaler().fit_transform(df[EGG_COLS].values)
    cca = CCA(n_components=3)
    U_c, V_c = cca.fit_transform(pca_20, Y_egg_std)
    cca_corrs = [float(stats.pearsonr(U_c[:, i], V_c[:, i])[0]) for i in range(3)]
    print("Top 3 Canonical Correlations (ECAPA-TDNN-VHE <-> Physical EGG):", [round(c, 4) for c in cca_corrs])

    # =========================================================================
    # EXPERIMENT 2: Within-Speaker Dynamic Pitch-Loading Stress Calibration (PSI)
    # =========================================================================
    print("Running Experiment 2: Within-Speaker Dynamic Pitch-Loading Stress Calibration...")
    # Map each session_id's modal vowel ('a_n') embedding and EGG/acoustic baseline
    modal_emb_map = {}
    for idx_row, r_row in df[df["task"] == "a_n"].iterrows():
        modal_emb_map[int(r_row["session_id"])] = embs[idx_row]

    # Compute out-of-fold normative transition vectors mu_Delta^(t) = E_Healthy[e_{j,t} - e_{j,a_n}]
    self_cos_div = np.zeros(len(df))
    psi_scores = np.zeros(len(df))

    for fold_idx in range(5):
        tr_h_mask = (df["fold"] != fold_idx).values & healthy_mask
        te_mask = (df["fold"] == fold_idx).values

        for t in TASK_ORDER:
            t_mask = (df["task"] == t).values
            tr_h_t = np.where(tr_h_mask & t_mask)[0]
            diffs_h = []
            for ii in tr_h_t:
                sid = int(df.iloc[ii]["session_id"])
                if sid in modal_emb_map:
                    diffs_h.append(embs[ii] - modal_emb_map[sid])
            mu_delta_t = np.mean(diffs_h, axis=0) if diffs_h else np.zeros(192)
            cov_delta_std = np.std(diffs_h, axis=0) + 1e-4 if diffs_h else np.ones(192)

            te_t_indices = np.where(te_mask & t_mask)[0]
            for ii in te_t_indices:
                sid = int(df.iloc[ii]["session_id"])
                e_modal = modal_emb_map[sid]
                self_cos_div[ii] = (1.0 - float(np.dot(embs[ii], e_modal))) * 100.0
                delta_vec = (embs[ii] - e_modal) - mu_delta_t
                psi_scores[ii] = float(np.linalg.norm(delta_vec / cov_delta_std))

    df["vhe_self_modal_div"] = self_cos_div
    df["vhe_psi_score"] = psi_scores

    # Save enriched multimodal table with Virtual EGG and PSI scores
    df.to_csv(os.path.join(DATA_DIR, "svd_multimodal_features_enriched.csv"), index=False)

    # Summarize pitch-loading dynamics across tasks and cohorts
    pitch_dynamics_rows = []
    for c in COHORT_ORDER:
        for t in TASK_ORDER:
            sub = df[(df["cohort"] == c) & (df["task"] == t)]
            pitch_dynamics_rows.append(
                {
                    "cohort": c,
                    "task": t,
                    "egg_cq_mean": float(sub["egg_cq"].mean()),
                    "egg_cq_sd": float(sub["egg_cq"].std()),
                    "egg_cqp_mean": float(sub["egg_cqp_pct"].mean()),
                    "egg_degg_norm_mean": float(sub["egg_degg_norm"].mean()),
                    "cpps_mean": float(sub["acoustic_cpps_db"].mean()),
                    "vhe_tc_score_mean": float(sub["vhe_tc_fatigue_score"].mean()),
                    "vhe_psi_mean": float(sub["vhe_psi_score"].mean()),
                    "vhe_psi_sd": float(sub["vhe_psi_score"].std()),
                }
            )
    pd.DataFrame(pitch_dynamics_rows).to_csv(
        os.path.join(RESULTS_DIR, "exp2_pitch_loading_trajectories.csv"), index=False
    )

    # =========================================================================
    # EXPERIMENT 3: Speaker-Independent Multi-Task & Virtual EGG Classification
    # =========================================================================
    print("Running Experiment 3: Speaker-Independent Ablation & Diagnostic Classification...")
    # Build speaker-level feature blocks across the 5 tasks
    sessions = speaker_df["session_id"].values
    n_spk = len(sessions)
    cohorts_spk = speaker_df["cohort"].values
    folds_spk = np.array([fold_assignments[sid] for sid in sessions])

    # Pre-extract PCA-16 of VHE embeddings per task inside each CV fold to avoid leakage
    task_row_indices = {
        t: np.array([df[(df["session_id"] == sid) & (df["task"] == t)].index[0] for sid in sessions])
        for t in TASK_ORDER
    }

    def get_speaker_blocks(fold_idx: int):
        tr_spk = folds_spk != fold_idx
        # 1. Modal Acoustics (M1)
        idx_an = task_row_indices["a_n"]
        X_m1 = df.loc[idx_an, ACOUSTIC_COLS].values

        # 2. Multi-Task Acoustics + Cross-Pitch Deltas (M2)
        ac_blocks = []
        an_ac = df.loc[idx_an, ACOUSTIC_COLS].values
        for t in TASK_ORDER:
            t_ac = df.loc[task_row_indices[t], ACOUSTIC_COLS].values
            ac_blocks.append(t_ac)
            if t != "a_n":
                ac_blocks.append(t_ac - an_ac)
        X_m2 = np.hstack(ac_blocks)

        # 3. Uncalibrated Auralis-VFS v1.0 (M3: global speech centroid C_h scores + raw modal PCA)
        v1_scores = np.column_stack(
            [
                df.loc[task_row_indices[t], ["vhe_cos_fatigue_score", "vhe_axis_score"]].values
                for t in TASK_ORDER
            ]
        )
        pca_m3 = PCA(n_components=12, random_state=42)
        e_an = embs[idx_an]
        pca_m3.fit(e_an[tr_spk])
        X_m3 = np.hstack([v1_scores, pca_m3.transform(e_an)])

        # 4. Task-Conditioned VHE on Modal /a/ Only (M4)
        tc_an = df.loc[
            idx_an,
            [
                "vhe_tc_fatigue_score",
                "vhe_tc_axis_proj",
                "vhe_cos_healthy",
                "vhe_cos_strained",
                "vhe_cos_stressed",
                "vhe_strain_stress_diff",
            ],
        ].values
        pca_m4 = PCA(n_components=18, random_state=42)
        pca_m4.fit(e_an[tr_spk])
        X_m4 = np.hstack([tc_an, pca_m4.transform(e_an)])

        # 5. Multi-Task VHE + Within-Speaker Pitch-Stress Calibration PSI (M5)
        vhe_mt_blocks = []
        for t in TASK_ORDER:
            idx_t = task_row_indices[t]
            e_t = embs[idx_t]
            pca_t = PCA(n_components=12, random_state=42)
            pca_t.fit(e_t[tr_spk])
            sc_t = df.loc[
                idx_t,
                [
                    "vhe_tc_fatigue_score",
                    "vhe_tc_axis_proj",
                    "vhe_self_modal_div",
                    "vhe_psi_score",
                    "vhe_strain_stress_diff",
                ],
            ].values
            vhe_mt_blocks.append(sc_t)
            vhe_mt_blocks.append(pca_t.transform(e_t))
            if t != "a_n":
                diff_e = e_t - e_an
                pca_d = PCA(n_components=8, random_state=42)
                pca_d.fit(diff_e[tr_spk])
                vhe_mt_blocks.append(pca_d.transform(diff_e))
        X_m5 = np.hstack(vhe_mt_blocks)

        # 6. Proposed Auralis-VFS v2.0: Multi-Task VHE + PSI + Distilled Virtual EGG + Acoustics (M6)
        virt_egg_cols = [f"virtual_{c}" for c in EGG_COLS]
        vegg_blocks = []
        an_vegg = df.loc[idx_an, virt_egg_cols].values
        for t in TASK_ORDER:
            t_vegg = df.loc[task_row_indices[t], virt_egg_cols].values
            vegg_blocks.append(t_vegg)
            if t != "a_n":
                vegg_blocks.append(t_vegg - an_vegg)
        X_m6 = np.hstack([X_m5, np.hstack(vegg_blocks), X_m2])

        # 7. Physical EGG Hardware Oracle (Audio + Physical EGG Electrodes at Test Time)
        phys_egg_blocks = []
        an_pegg = df.loc[idx_an, EGG_COLS].values
        for t in TASK_ORDER:
            t_pegg = df.loc[task_row_indices[t], EGG_COLS].values
            phys_egg_blocks.append(t_pegg)
            if t != "a_n":
                phys_egg_blocks.append(t_pegg - an_pegg)
        X_oracle = np.hstack([X_m6, np.hstack(phys_egg_blocks)])

        return {
            "M1_Modal_Acoustics": X_m1,
            "M2_MultiTask_Acoustics": X_m2,
            "M3_Auralis_v1_Uncalibrated": X_m3,
            "M4_VHE_Modal_Calibrated": X_m4,
            "M5_VHE_MultiTask_PSI": X_m5,
            "M6_Auralis_v2_VirtualEGG_Proposed": X_m6,
            "Oracle_Audio_Plus_Physical_EGG": X_oracle,
        }

    # Evaluate across 4 clinical diagnostic tasks:
    # Task A: Binary Screening (Healthy vs. Dysphonic)
    # Task B: 3-Class Etiological Grouping (Healthy vs. Functional [Hyper+Hypo] vs. Organic/Neurogenic [Structural+RLN])
    # Task C: Functional Phenotype Differentiation (Hyperfunctional vs. Hypofunctional/Phonasthenia)
    # Task D: Hyperfunctional vs. Neurogenic RLN Paralysis Differentiation
    # Task E: Full 5-Class Differential Diagnosis

    y_binary = (cohorts_spk != "Healthy").astype(int)
    etio_map = {
        "Healthy": 0,
        "Hyperfunctional": 1,
        "Hypofunctional_Phonasthenia": 1,
        "Structural_Lesions": 2,
        "RLN_Paralysis": 2,
    }
    y_3class = np.array([etio_map[c] for c in cohorts_spk])
    y_5class = np.array([COHORT_ORDER.index(c) for c in cohorts_spk])

    model_names = [
        "M1_Modal_Acoustics",
        "M2_MultiTask_Acoustics",
        "M3_Auralis_v1_Uncalibrated",
        "M4_VHE_Modal_Calibrated",
        "M5_VHE_MultiTask_PSI",
        "M6_Auralis_v2_VirtualEGG_Proposed",
        "Oracle_Audio_Plus_Physical_EGG",
    ]

    oof_preds_binary = {m: np.zeros(n_spk) for m in model_names}
    oof_probs_binary = {m: np.zeros(n_spk) for m in model_names}
    oof_preds_3class = {m: np.zeros(n_spk, dtype=int) for m in model_names}
    oof_probs_3class = {m: np.zeros((n_spk, 3)) for m in model_names}
    oof_preds_5class = {m: np.zeros(n_spk, dtype=int) for m in model_names}
    oof_probs_5class = {m: np.zeros((n_spk, 5)) for m in model_names}

    def build_ensemble(seed: int = 42):
        clf1 = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=seed)
        clf2 = ExtraTreesClassifier(
            n_estimators=300, max_depth=12, class_weight="balanced", random_state=seed
        )
        clf3 = MLPClassifier(
            hidden_layer_sizes=(96, 48),
            alpha=1.0,
            max_iter=500,
            early_stopping=False,
            random_state=seed,
        )
        return VotingClassifier(
            estimators=[("lr", clf1), ("et", clf2), ("mlp", clf3)],
            voting="soft",
            weights=[1.2, 1.5, 1.0],
        )

    for fold_idx in range(5):
        tr = folds_spk != fold_idx
        te = folds_spk == fold_idx
        blocks = get_speaker_blocks(fold_idx)

        for m_name, X_raw in blocks.items():
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_raw[tr])
            X_te = sc.transform(X_raw[te])

            # Binary
            ens_bin = build_ensemble(42 + fold_idx)
            ens_bin.fit(X_tr, y_binary[tr])
            oof_probs_binary[m_name][te] = ens_bin.predict_proba(X_te)[:, 1]
            oof_preds_binary[m_name][te] = (oof_probs_binary[m_name][te] >= 0.5).astype(int)

            # 3-Class Etiological
            ens_3 = build_ensemble(142 + fold_idx)
            ens_3.fit(X_tr, y_3class[tr])
            oof_probs_3class[m_name][te] = ens_3.predict_proba(X_te)
            oof_preds_3class[m_name][te] = np.argmax(oof_probs_3class[m_name][te], axis=1)

            # 5-Class Differential
            ens_5 = build_ensemble(242 + fold_idx)
            ens_5.fit(X_tr, y_5class[tr])
            oof_probs_5class[m_name][te] = ens_5.predict_proba(X_te)
            oof_preds_5class[m_name][te] = np.argmax(oof_probs_5class[m_name][te], axis=1)

    ablation_rows = []
    # Mask for Functional Subtype Differentiation (Hyperfunctional vs Hypofunctional_Phonasthenia)
    func_mask = np.isin(cohorts_spk, ["Hyperfunctional", "Hypofunctional_Phonasthenia"])
    y_func_true = (cohorts_spk[func_mask] == "Hyperfunctional").astype(int)

    # Mask for Hyperfunctional vs RLN Paralysis
    hr_mask = np.isin(cohorts_spk, ["Hyperfunctional", "RLN_Paralysis"])
    y_hr_true = (cohorts_spk[hr_mask] == "RLN_Paralysis").astype(int)

    for m_name in model_names:
        # Binary metrics
        acc_bin = accuracy_score(y_binary, oof_preds_binary[m_name])
        f1_bin = f1_score(y_binary, oof_preds_binary[m_name], average="macro")
        auc_bin = roc_auc_score(y_binary, oof_probs_binary[m_name])

        # 3-Class metrics
        acc_3 = accuracy_score(y_3class, oof_preds_3class[m_name])
        f1_3 = f1_score(y_3class, oof_preds_3class[m_name], average="macro")
        auc_3 = roc_auc_score(y_3class, oof_probs_3class[m_name], multi_class="ovr", average="macro")

        # 5-Class metrics
        acc_5 = accuracy_score(y_5class, oof_preds_5class[m_name])
        f1_5 = f1_score(y_5class, oof_preds_5class[m_name], average="macro")
        auc_5 = roc_auc_score(y_5class, oof_probs_5class[m_name], multi_class="ovr", average="macro")

        # Functional Subtype (Hyperfunctional [idx 1] vs Hypofunctional_Phonasthenia [idx 2])
        p_hyper_func = oof_probs_5class[m_name][func_mask, 1] / (
            oof_probs_5class[m_name][func_mask, 1] + oof_probs_5class[m_name][func_mask, 2] + 1e-12
        )
        auc_func = roc_auc_score(y_func_true, p_hyper_func)
        acc_func = accuracy_score(y_func_true, (p_hyper_func >= 0.5).astype(int))

        # Hyperfunctional [idx 1] vs RLN Paralysis [idx 4]
        p_rln_hr = oof_probs_5class[m_name][hr_mask, 4] / (
            oof_probs_5class[m_name][hr_mask, 1] + oof_probs_5class[m_name][hr_mask, 4] + 1e-12
        )
        auc_hr = roc_auc_score(y_hr_true, p_rln_hr)
        acc_hr = accuracy_score(y_hr_true, (p_rln_hr >= 0.5).astype(int))

        ablation_rows.append(
            {
                "model": m_name,
                "binary_acc": float(acc_bin),
                "binary_macro_f1": float(f1_bin),
                "binary_auc": float(auc_bin),
                "etio3_acc": float(acc_3),
                "etio3_macro_f1": float(f1_3),
                "etio3_macro_auc": float(auc_3),
                "diff5_acc": float(acc_5),
                "diff5_macro_f1": float(f1_5),
                "diff5_macro_auc": float(auc_5),
                "hyper_vs_hypo_acc": float(acc_func),
                "hyper_vs_hypo_auc": float(auc_func),
                "hyper_vs_rln_acc": float(acc_hr),
                "hyper_vs_rln_auc": float(auc_hr),
            }
        )

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(os.path.join(RESULTS_DIR, "exp3_model_ablation_benchmark.csv"), index=False)
    print("\n=== Experiment 3 Model Ablation Benchmark ===")
    print(ablation_df.to_string(index=False))

    # Save out-of-fold predictions and confusion matrices for M6 (Proposed) and M3 (Auralis v1.0)
    cm_5_m6 = confusion_matrix(y_5class, oof_preds_5class["M6_Auralis_v2_VirtualEGG_Proposed"])
    cm_3_m6 = confusion_matrix(y_3class, oof_preds_3class["M6_Auralis_v2_VirtualEGG_Proposed"])
    np.savez(
        os.path.join(RESULTS_DIR, "exp3_oof_predictions.npz"),
        y_binary=y_binary,
        y_3class=y_3class,
        y_5class=y_5class,
        cohorts_spk=cohorts_spk,
        cm_5_m6=cm_5_m6,
        cm_3_m6=cm_3_m6,
        probs_5_m6=oof_probs_5class["M6_Auralis_v2_VirtualEGG_Proposed"],
        probs_5_m3=oof_probs_5class["M3_Auralis_v1_Uncalibrated"],
        probs_5_m1=oof_probs_5class["M1_Modal_Acoustics"],
        probs_5_oracle=oof_probs_5class["Oracle_Audio_Plus_Physical_EGG"],
        U_cca=U_c,
        V_cca=V_c,
        cca_corrs=np.array(cca_corrs),
    )

    # Per-class precision, recall, F1, and AUC for Proposed M6 on 5-class & 3-class tasks
    prec5, rec5, f1_5_per, sup5 = precision_recall_fscore_support(
        y_5class, oof_preds_5class["M6_Auralis_v2_VirtualEGG_Proposed"], labels=[0, 1, 2, 3, 4]
    )
    per_class_rows = []
    for idx_c, c_name in enumerate(COHORT_ORDER):
        y_c_bin = (y_5class == idx_c).astype(int)
        auc_c = roc_auc_score(y_c_bin, oof_probs_5class["M6_Auralis_v2_VirtualEGG_Proposed"][:, idx_c])
        per_class_rows.append(
            {
                "cohort": c_name,
                "precision": float(prec5[idx_c]),
                "recall": float(rec5[idx_c]),
                "f1_score": float(f1_5_per[idx_c]),
                "ovr_auc": float(auc_c),
                "support_speakers": int(sup5[idx_c]),
                "support_recordings": int(sup5[idx_c] * 5),
            }
        )
    pd.DataFrame(per_class_rows).to_csv(
        os.path.join(RESULTS_DIR, "exp3_m6_per_class_metrics.csv"), index=False
    )

    print("All experiments completed and saved to results/!")


if __name__ == "__main__":
    run_all_experiments()
