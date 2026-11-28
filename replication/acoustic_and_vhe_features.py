"""
Clinical Acoustic & Contrastive Vocal Health Embedding (ECAPA-TDNN-VHE) Extractor
=================================================================================
Extracts:
1. Clinical acoustic voice quality biomarkers via Praat/Parselmouth & SciPy:
   - Smoothed Cepstral Peak Prominence (CPPS, dB)
   - Fundamental Frequency (F0 mean, SD, and pitch excursion range in semitones)
   - Cycle-to-cycle frequency perturbation (Local Jitter %, RAP %)
   - Cycle-to-cycle amplitude perturbation (Local Shimmer %, APQ3 %)
   - Harmonics-to-Noise Ratio (HNR, dB)
   - Spectral tilt markers (H1-H2 harmonic difference dB, Alpha Ratio dB)
2. Deep Contrastive Vocal Health Embeddings (ECAPA-TDNN-VHE / Auralis-VFS):
   - 192-dimensional L2-normalized embedding e
   - Population Healthy Centroid Cosine Deviation Score: (1 - cos(e, C_h)) * 100
   - Auralis-VFS Fatigue Axis Projection Score
   - Cosine similarities to Healthy, Strained, and Stressed reference centroids
"""

from typing import Dict, Tuple
import numpy as np
import scipy.signal
import parselmouth
from parselmouth.praat import call
from auralis.ecapa import ECAPAENCODER
from auralis.config import REF_C_H, FATIGUE_AXIS, REF_EMB, LOW_PERCENTILE, HIGH_PERCENTILE
from auralis.scorer import score_emb


class VocalHealthFeatureExtractor:
    def __init__(self):
        self.encoder = ECAPAENCODER()
        c_h_raw = np.load(REF_C_H).flatten().astype(np.float64)
        self.c_h = c_h_raw / (np.linalg.norm(c_h_raw) + 1e-12)
        self.f_axis = np.load(FATIGUE_AXIS).flatten().astype(np.float64)
        self.raw_low = float(np.load(LOW_PERCENTILE)["arr_0"])
        self.raw_high = float(np.load(HIGH_PERCENTILE)["arr_0"])

        ref_dict = np.load(REF_EMB, allow_pickle=True).item()
        self.centroids = {}
        for state_name, arr in ref_dict.items():
            mat = np.asarray(arr, dtype=np.float64)
            norms = np.linalg.norm(mat, axis=-1, keepdims=True) + 1e-12
            mean_vec = np.mean(mat / norms, axis=0)
            self.centroids[state_name] = mean_vec / (np.linalg.norm(mean_vec) + 1e-12)

    def extract_all(
        self, audio_raw: np.ndarray, fs: int = 50000
    ) -> Tuple[Dict[str, float], np.ndarray]:
        """
        Extracts clinical acoustic features, VHE scalar scores, and the 192-D L2-normalized
        ECAPA-TDNN-VHE embedding from a raw audio waveform.
        """
        x = np.asarray(audio_raw, dtype=np.float64).flatten()
        if x.size < int(0.15 * fs):
            return _default_acoustic_dict(), np.zeros(192, dtype=np.float32)

        x = x - np.mean(x)
        peak = np.max(np.abs(x))
        if peak > 1e-8:
            x = x / peak

        ac_dict = extract_clinical_acoustics(x, fs=fs)

        # Resample from fs (50 kHz) to 16 kHz for ECAPA-TDNN-VHE
        if fs != 16000:
            x_16k = scipy.signal.resample_poly(x, 16, int(fs // 1000)).astype(np.float32)
        else:
            x_16k = x.astype(np.float32)

        raw_emb = self.encoder.encode(x_16k).flatten().astype(np.float64)
        emb_norm = raw_emb / (np.linalg.norm(raw_emb) + 1e-12)

        cos_h = float(np.dot(emb_norm, self.c_h))
        cos_fatigue_score = float((1.0 - cos_h) * 100.0)
        axis_score = float(
            score_emb(
                raw_emb,
                C_h=np.load(REF_C_H),
                fatigue_axis=self.f_axis,
                raw_low=self.raw_low,
                raw_high=self.raw_high,
                method="sigmoid",
            )
        )

        cos_strained = float(np.dot(emb_norm, self.centroids["strained"]))
        cos_stressed = float(np.dot(emb_norm, self.centroids["stressed"]))
        strain_stress_index = float(((cos_strained + cos_stressed) * 0.5 - cos_h) * 100.0)

        ac_dict.update(
            {
                "vhe_cos_fatigue_score": cos_fatigue_score,
                "vhe_axis_score": axis_score,
                "vhe_cos_healthy": cos_h,
                "vhe_cos_strained": cos_strained,
                "vhe_cos_stressed": cos_stressed,
                "vhe_strain_stress_diff": strain_stress_index,
            }
        )
        return ac_dict, emb_norm.astype(np.float32)


def extract_clinical_acoustics(x: np.ndarray, fs: int = 50000) -> Dict[str, float]:
    """Extracts Praat/Parselmouth and spectral clinical voice quality metrics."""
    # Downsample to 25 kHz for fast, standard Praat analysis
    target_fs = 25000
    if fs == 50000:
        x_proc = x[::2].copy()
    elif fs != target_fs:
        x_proc = scipy.signal.resample_poly(x, target_fs, fs)
    else:
        x_proc = x.copy()

    snd = parselmouth.Sound(x_proc, sampling_frequency=float(target_fs))

    # 1. CPPS (dB)
    try:
        cepstrogram = call(snd, "To PowerCepstrogram", 60.0, 0.002, 5000.0, 50.0)
        cpps = float(
            call(
                cepstrogram,
                "Get CPPS",
                True,
                0.01,
                0.001,
                60.0,
                330.0,
                0.05,
                "parabolic",
                0.001,
                0.05,
                "Straight",
                "Robust",
            )
        )
        if np.isnan(cpps) or np.isinf(cpps):
            cpps = np.nan
    except Exception:
        cpps = np.nan

    # 2. Pitch (F0 mean, SD, and excursion range in semitones)
    try:
        pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=65.0, pitch_ceiling=500.0)
        f0_vals = pitch.selected_array["frequency"]
        f0_voiced = f0_vals[f0_vals > 0]
        if f0_voiced.size >= 3:
            f0_mean = float(np.mean(f0_voiced))
            f0_sd = float(np.std(f0_voiced))
            p5 = float(np.percentile(f0_voiced, 5))
            p95 = float(np.percentile(f0_voiced, 95))
            f0_range_st = float(12.0 * np.log2(max(p95, 1.0) / max(p5, 1.0)))
        else:
            f0_mean, f0_sd, f0_range_st = np.nan, np.nan, 0.0
    except Exception:
        f0_mean, f0_sd, f0_range_st = np.nan, np.nan, 0.0

    # 3. PointProcess Jitter & Shimmer
    try:
        pp = call(snd, "To PointProcess (periodic, cc)", 65.0, 500.0)
        jitter_loc = float(call(pp, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3)) * 100.0
        jitter_rap = float(call(pp, "Get jitter (rap)", 0.0, 0.0, 0.0001, 0.02, 1.3)) * 100.0
        shimmer_loc = (
            float(call([snd, pp], "Get shimmer (local)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6))
            * 100.0
        )
        shimmer_apq3 = (
            float(call([snd, pp], "Get shimmer (apq3)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6))
            * 100.0
        )
    except Exception:
        jitter_loc, jitter_rap, shimmer_loc, shimmer_apq3 = np.nan, np.nan, np.nan, np.nan

    # 4. Harmonics-to-Noise Ratio (HNR, dB)
    try:
        harm = call(snd, "To Harmonicity (cc)", 0.01, 65.0, 0.1, 1.0)
        hnr = float(call(harm, "Get mean", 0.0, 0.0))
        if np.isnan(hnr) or hnr < -50:
            hnr = np.nan
    except Exception:
        hnr = np.nan

    # 5. Spectral Tilt: Alpha Ratio (50-1000 Hz vs 1000-5000 Hz) & H1-H2 (dB)
    freqs, psd = scipy.signal.welch(x_proc, fs=target_fs, nperseg=min(2048, x_proc.size))
    psd = psd + 1e-15
    e_low = float(np.sum(psd[(freqs >= 50.0) & (freqs < 1000.0)]))
    e_high = float(np.sum(psd[(freqs >= 1000.0) & (freqs <= 5000.0)]))
    alpha_ratio_db = float(10.0 * np.log10((e_high + 1e-15) / (e_low + 1e-15)))

    if not np.isnan(f0_mean) and f0_mean > 65.0:
        bw = 30.0
        h1_mask = (freqs >= f0_mean - bw) & (freqs <= f0_mean + bw)
        h2_mask = (freqs >= 2.0 * f0_mean - bw) & (freqs <= 2.0 * f0_mean + bw)
        if np.any(h1_mask) and np.any(h2_mask):
            h1_db = float(10.0 * np.log10(np.max(psd[h1_mask])))
            h2_db = float(10.0 * np.log10(np.max(psd[h2_mask])))
            h1_h2_db = h1_db - h2_db
        else:
            h1_h2_db = np.nan
    else:
        h1_h2_db = np.nan

    return {
        "acoustic_cpps_db": cpps,
        "acoustic_f0_hz": f0_mean,
        "acoustic_f0_sd_hz": f0_sd,
        "acoustic_f0_range_st": f0_range_st,
        "acoustic_jitter_pct": jitter_loc,
        "acoustic_jitter_rap_pct": jitter_rap,
        "acoustic_shimmer_pct": shimmer_loc,
        "acoustic_shimmer_apq3_pct": shimmer_apq3,
        "acoustic_hnr_db": hnr,
        "acoustic_alpha_ratio_db": alpha_ratio_db,
        "acoustic_h1_h2_db": h1_h2_db,
    }


def _default_acoustic_dict() -> Dict[str, float]:
    return {
        "acoustic_cpps_db": np.nan,
        "acoustic_f0_hz": np.nan,
        "acoustic_f0_sd_hz": np.nan,
        "acoustic_f0_range_st": np.nan,
        "acoustic_jitter_pct": np.nan,
        "acoustic_jitter_rap_pct": np.nan,
        "acoustic_shimmer_pct": np.nan,
        "acoustic_shimmer_apq3_pct": np.nan,
        "acoustic_hnr_db": np.nan,
        "acoustic_alpha_ratio_db": np.nan,
        "acoustic_h1_h2_db": np.nan,
        "vhe_cos_fatigue_score": np.nan,
        "vhe_axis_score": np.nan,
        "vhe_cos_healthy": np.nan,
        "vhe_cos_strained": np.nan,
        "vhe_cos_stressed": np.nan,
        "vhe_strain_stress_diff": np.nan,
    }
