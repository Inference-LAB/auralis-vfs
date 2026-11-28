from .config import (
    LOW_PERCENTILE, HIGH_PERCENTILE, FATIGUE_AXIS, REF_C_H,
    TASK_CENTROIDS, PSI_CALIBRATOR, VIRTUAL_EGG_HEAD
)
import numpy as np
from .ecapa import ECAPAENCODER
from .config import CONFIG
from pathlib import Path
from typing import Dict, Any, Optional, Union
from .validators import validate_audio_file
from .processing import load_audio, AudioLoadError

C_h = np.load(REF_C_H)
fatigue_axis = np.load(FATIGUE_AXIS)
low = float(np.load(LOW_PERCENTILE)["arr_0"])
high = float(np.load(HIGH_PERCENTILE)["arr_0"])

_encoder = ECAPAENCODER()

# Lazy loaded v2 artifacts
_task_centroids_data = None
_psi_calibrator_data = None
_virtual_egg_data = None

def _get_v2_data():
    global _task_centroids_data, _psi_calibrator_data, _virtual_egg_data
    if _task_centroids_data is None and TASK_CENTROIDS.exists():
        _task_centroids_data = np.load(TASK_CENTROIDS)
    if _psi_calibrator_data is None and PSI_CALIBRATOR.exists():
        _psi_calibrator_data = np.load(PSI_CALIBRATOR)
    if _virtual_egg_data is None and VIRTUAL_EGG_HEAD.exists():
        _virtual_egg_data = np.load(VIRTUAL_EGG_HEAD)
    return _task_centroids_data, _psi_calibrator_data, _virtual_egg_data

def score_emb(embedding, C_h, fatigue_axis, raw_low, raw_high, method='sigmoid'):
    raw = np.dot(C_h - embedding, fatigue_axis)

    normalized = (raw - raw_low) / (raw_high - raw_low)

    normalized = np.clip(normalized, -0.5, 1.05)

    if method == "linear":
        score = normalized * 100

    elif method == "sigmoid":
        midpoint = 0.5
        scale = 0.25
        score = 1 / (1 + np.exp(-(normalized - midpoint) / scale)) * 100

    elif method == 'smooth_linear':
        scale = 10
        score = normalized * 100
        score = 100 / (1 + np.exp(- (score - 50) / scale))
    else:
        raise ValueError("method must be 'linear', 'sigmoid', or 'smooth_linear'")

    score  = np.clip(score, 0, 100)
    if isinstance(score, np.ndarray):
        score = score.item()
    return float(score)

def score_waveform(waveform: np.ndarray) -> float:
    emb = _encoder.encode(waveform)
    score = score_emb(emb, C_h=C_h, fatigue_axis=fatigue_axis, raw_low=low, raw_high=high)
    return score

def score_audio(path: str | Path) -> float:
    path = Path(path)
    validate_audio_file(path)
    waveform = load_audio(path)
    return score_waveform(waveform)

# =========================================================================
# AURALIS-VFS v2.0 EXTENSIONS (Task-Conditioned, PSI, Virtual EGG)
# =========================================================================
def score_task_conditioned(embedding: np.ndarray, task: str = "a_n") -> float:
    """
    Computes Task-Conditioned Centroid Calibration Score (Score_TC):
    Score_TC(e, t) = (1 - e^T C_h^(t)) * 100
    Eliminates false-positive strain on sustained vowels while preserving diagnostic effect size.
    """
    tc_data, _, _ = _get_v2_data()
    if tc_data is None:
        raise FileNotFoundError(f"Task-conditioned centroids file not found at {TASK_CENTROIDS}")
    
    key = f"unit_{task}"
    if key not in tc_data:
        raise ValueError(f"Unknown task '{task}'. Valid tasks: a_n, a_l, a_h, a_lhl, phrase")
    
    c_unit = tc_data[key].flatten()
    e_flat = np.asarray(embedding, dtype=np.float64).flatten()
    e_unit = e_flat / (np.linalg.norm(e_flat) + 1e-12)
    cos_sim = float(np.dot(e_unit, c_unit))
    score = (1.0 - cos_sim) * 100.0
    return float(np.clip(score, 0.0, 100.0))

def compute_psi(embedding_stressed: np.ndarray, embedding_modal: np.ndarray, task: str = "a_lhl") -> float:
    """
    Computes Within-Speaker Phonatory Stress Index (PSI):
    PSI(j, t) = sqrt( (delta_e - mu_delta)^T Sigma_delta^-1 (delta_e - mu_delta) )
    Quantifies dynamic pitch-loading trajectory breakdown relative to normative baseline.
    """
    _, psi_data, _ = _get_v2_data()
    if psi_data is None:
        raise FileNotFoundError(f"PSI calibration parameters file not found at {PSI_CALIBRATOR}")
    
    mu_key = f"mu_{task}"
    cov_key = f"cov_inv_{task}"
    if mu_key not in psi_data or cov_key not in psi_data:
        raise ValueError(f"Unknown task for PSI '{task}'. Valid tasks: a_l, a_h, a_lhl, phrase")
    
    e_s_flat = np.asarray(embedding_stressed, dtype=np.float64).flatten()
    e_m_flat = np.asarray(embedding_modal, dtype=np.float64).flatten()
    e_str = e_s_flat / (np.linalg.norm(e_s_flat) + 1e-12)
    e_mod = e_m_flat / (np.linalg.norm(e_m_flat) + 1e-12)
    delta = e_str - e_mod
    
    mu_delta = psi_data[mu_key].flatten()
    cov_inv = psi_data[cov_key]
    
    diff = delta - mu_delta
    psi = float(np.sqrt(np.maximum(0.0, diff.T @ cov_inv @ diff)))
    return psi

def predict_virtual_egg(
    embedding: np.ndarray,
    acoustic_features: Optional[Dict[str, float]] = None,
    task: str = "a_n"
) -> Dict[str, float]:
    """
    Non-invasively predicts cycle-resolved physiological EGG contact biomarkers:
    y_hat_EGG = W_virt^T [e; x_acoustic; t_onehot] + b_virt
    """
    _, _, vegg_data = _get_v2_data()
    if vegg_data is None:
        raise FileNotFoundError(f"Virtual EGG projection head not found at {VIRTUAL_EGG_HEAD}")
    
    W_virt = vegg_data["W_virt"]
    b_virt = vegg_data["b_virt"]
    ac_mean = vegg_data["ac_mean"]
    ac_scale = vegg_data["ac_scale"]
    feature_cols = list(vegg_data["feature_cols"])
    task_order = list(vegg_data["task_order"])
    target_cols = list(vegg_data["target_egg_cols"])
    
    e_unit = embedding.flatten() / (np.linalg.norm(embedding) + 1e-12)
    
    if acoustic_features is None:
        ac_scaled = np.zeros(len(feature_cols), dtype=np.float32)
    else:
        ac_raw = np.array([acoustic_features.get(c, ac_mean[i]) for i, c in enumerate(feature_cols)], dtype=np.float32)
        ac_scaled = (ac_raw - ac_mean) / (ac_scale + 1e-12)
        
    task_onehot = np.zeros(len(task_order), dtype=np.float32)
    if task in task_order:
        task_onehot[task_order.index(task)] = 1.0
    else:
        task_onehot[0] = 1.0
        
    x_input = np.concatenate([e_unit, ac_scaled, task_onehot])
    y_pred = x_input @ W_virt + b_virt
    
    return {col: float(y_pred[i]) for i, col in enumerate(target_cols)}

def score_v2(
    waveform: np.ndarray,
    task: str = "a_n",
    baseline_modal_waveform: Optional[np.ndarray] = None,
    acoustic_features: Optional[Dict[str, float]] = None
) -> Dict[str, Any]:
    """
    End-to-end Auralis-VFS v2.0 assessment pipeline:
    Extracts 192-D VHE embedding, computes task-conditioned fatigue score,
    reconstructs cycle-resolved Virtual EGG contact biomarkers, and calculates
    Phonatory Stress Index (PSI) if a modal baseline waveform is provided.
    """
    emb = _encoder.encode(waveform)
    score_tc = score_task_conditioned(emb, task=task)
    score_v1 = score_emb(emb, C_h=C_h, fatigue_axis=fatigue_axis, raw_low=low, raw_high=high)
    virtual_egg = predict_virtual_egg(emb, acoustic_features=acoustic_features, task=task)
    
    res = {
        "task": task,
        "task_conditioned_score": score_tc,
        "v1_uncalibrated_score": score_v1,
        "virtual_egg_biomarkers": virtual_egg,
        "embedding": emb
    }
    
    if baseline_modal_waveform is not None:
        emb_modal = _encoder.encode(baseline_modal_waveform)
        res["psi_score"] = compute_psi(emb, emb_modal, task=task)
        
    return res