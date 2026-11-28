"""
Electroglottographic (EGG) Cycle-Resolved Glottal Contact Biomechanics Module
=============================================================================
Extracts physiological vocal fold contact biomarkers from 50 kHz Electroglottography
(EGG) waveforms and their time derivatives (dEGG) following clinical laryngology
standards (Howard, 1995; Henrich et al., 2004; Herbst, 2020):

- Contact Quotient (CQ): Proportion of the glottal vibratory cycle with vocal fold contact
  (both 35% threshold criterion CQ_thresh and derivative GCI-to-GOI criterion CQ_degg).
- Open Quotient (OQ = 1 - CQ): Proportion of the cycle in the open glottal phase.
- Contact Quotient Perturbation (CQP, %): Cycle-to-cycle variability (SD and 3-cycle RAP)
  of vocal fold contact duration, indexing adductory stability.
- Contact Speed / Closing Asymmetry Quotient (SQ_EGG): Ratio of contact-establishment
  to contact-breaking duration and dEGG closing-to-opening peak ratio (R_dEGG).
- Normalized Peak Closure Sharpness (dEGG_norm): Dimensionless maximum closing velocity
  normalized by cycle peak-to-peak amplitude and fundamental period T0, quantifying
  vocal fold impact abruptness.
- Glottal Fundamental Frequency & Perturbation (F0_EGG, Jitter_EGG, Shimmer_EGG).
"""

from typing import Dict
import numpy as np
import scipy.signal


def extract_egg_biomechanics(egg_raw: np.ndarray, fs: int = 50000) -> Dict[str, float]:
    """
    Extracts cycle-resolved physiological EGG glottal contact biomarkers.

    Parameters
    ----------
    egg_raw : np.ndarray
        Raw 1D electroglottographic waveform (typically sampled at 50 kHz).
    fs : int
        Sampling frequency in Hz (default 50000).

    Returns
    -------
    Dict[str, float]
        Dictionary of physiological EGG biomarkers.
    """
    x = np.asarray(egg_raw, dtype=np.float64).flatten()
    if x.size < int(0.15 * fs):
        return _default_egg_dict()

    # Remove DC offset and normalize scale
    x = x - np.mean(x)
    max_abs = np.max(np.abs(x))
    if max_abs < 1e-8:
        return _default_egg_dict()
    x = x / max_abs

    # Zero-phase bandpass filter (45 Hz - 4500 Hz) to remove slow vertical laryngeal
    # movement (Gx baseline drift) and high-frequency electrode thermal noise
    sos_bp = scipy.signal.butter(4, [45.0, min(4500.0, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
    egg = scipy.signal.sosfiltfilt(sos_bp, x)

    # Smooth derivative dEGG/dt using Savitzky-Golay filter (window ~0.6 ms)
    win_len = max(5, int(round(0.0006 * fs)) | 1)
    degg = scipy.signal.savgol_filter(egg, window_length=win_len, polyorder=2, deriv=1, delta=1.0 / fs)

    # Automatic polarity standardization (Herbst, 2020):
    # Vocal fold closure (GCI) is more abrupt than opening (GOI), yielding sharper dEGG extrema.
    p98_pos = np.percentile(degg, 98.5)
    p98_neg = np.abs(np.percentile(degg, 1.5))
    if p98_neg > 1.15 * p98_pos:
        egg = -egg
        degg = -degg

    # Select middle 80% active voiced region to avoid onset/offset artifacts
    n = egg.size
    s_idx = int(0.10 * n)
    e_idx = int(0.90 * n)
    if e_idx - s_idx > int(0.2 * fs):
        egg_seg = egg[s_idx:e_idx]
        degg_seg = degg[s_idx:e_idx]
    else:
        egg_seg = egg
        degg_seg = degg

    # Estimate fundamental frequency F0_EGG via autocorrelation on low-passed EGG (65 - 450 Hz)
    sos_f0 = scipy.signal.butter(4, [65.0, 450.0], btype="bandpass", fs=fs, output="sos")
    egg_f0 = scipy.signal.sosfiltfilt(sos_f0, egg_seg)
    corr = scipy.signal.correlate(egg_f0, egg_f0, mode="full")
    corr = corr[corr.size // 2 :]
    min_lag = int(fs / 450.0)
    max_lag = min(corr.size - 1, int(fs / 65.0))
    if max_lag <= min_lag:
        return _default_egg_dict()

    search_region = corr[min_lag:max_lag]
    best_lag = min_lag + int(np.argmax(search_region))
    f0_est = float(fs / best_lag)
    t0_samples = best_lag

    # Detect Glottal Closure Instants (GCIs) as positive peaks of dEGG separated by >= 0.65 * T0
    min_dist = max(10, int(0.65 * t0_samples))
    prom_thresh = max(1e-4, 0.20 * np.percentile(degg_seg, 97))
    gci_peaks, _ = scipy.signal.find_peaks(degg_seg, distance=min_dist, prominence=prom_thresh)

    if gci_peaks.size < 5:
        return _default_egg_dict()

    cq_thresh_list = []
    cq_degg_list = []
    sq_egg_list = []
    r_degg_list = []
    degg_norm_list = []
    periods_sec = []
    cycle_amps = []

    for k in range(gci_peaks.size - 1):
        i0 = int(gci_peaks[k])
        i1 = int(gci_peaks[k + 1])
        T_samp = i1 - i0
        # Enforce plausible cycle period within [0.55, 1.65] of median F0 period
        if T_samp < 0.55 * t0_samples or T_samp > 1.65 * t0_samples:
            continue

        # Define cycle window starting slightly before GCI to capture full contact pulse
        pre = max(0, i0 - int(0.20 * T_samp))
        post = min(egg_seg.size, pre + T_samp)
        if post - pre < int(0.5 * t0_samples):
            continue

        cyc_egg = egg_seg[pre:post]
        cyc_degg = degg_seg[pre:post]

        c_min = float(np.min(cyc_egg))
        c_max = float(np.max(cyc_egg))
        c_amp = c_max - c_min
        if c_amp <= 1e-6:
            continue

        cyc_norm = (cyc_egg - c_min) / c_amp

        # 1. Threshold Contact Quotient (Howard 35% criterion)
        cq_35 = float(np.mean(cyc_norm >= 0.35))

        # 2. Derivative-based Contact Quotient (GCI to GOI minimum of dEGG)
        gci_local = int(np.argmax(cyc_degg[: int(0.65 * cyc_degg.size)]))
        if gci_local + 3 < cyc_degg.size:
            goi_local = gci_local + int(np.argmin(cyc_degg[gci_local:]))
            cq_d = float((goi_local - gci_local) / float(T_samp))
        else:
            cq_d = cq_35
        cq_d = float(np.clip(cq_d, 0.10, 0.90))
        cq_blend = 0.5 * cq_35 + 0.5 * cq_d

        # 3. Contact Closing vs Opening Speed Asymmetry (SQ_EGG)
        peak_idx = int(np.argmax(cyc_norm))
        above_10 = np.where(cyc_norm >= 0.15)[0]
        if above_10.size >= 4:
            t_start = int(above_10[0])
            t_end = int(above_10[-1])
            t_rising = max(1, peak_idx - t_start)
            t_falling = max(1, t_end - peak_idx)
            # Higher closing-to-opening symmetry or steepness
            sq_val = float(t_falling / t_rising)
            sq_egg_list.append(float(np.clip(sq_val, 0.1, 10.0)))

        # 4. Derivative Closing-to-Opening Peak Ratio (R_dEGG) & Normalized Closure Sharpness
        max_pos_degg = float(np.max(cyc_degg))
        max_neg_degg = float(np.abs(np.min(cyc_degg))) + 1e-8
        r_degg = float(np.clip(max_pos_degg / max_neg_degg, 0.1, 12.0))

        T_sec = float(T_samp) / float(fs)
        # Dimensionless normalized peak closing velocity: (dEGG_max * T0) / Amp
        degg_norm = float(np.clip((max_pos_degg * T_sec) / c_amp, 0.5, 40.0))

        cq_thresh_list.append(cq_35)
        cq_degg_list.append(cq_blend)
        r_degg_list.append(r_degg)
        degg_norm_list.append(degg_norm)
        periods_sec.append(T_sec)
        cycle_amps.append(c_amp)

    if len(cq_degg_list) < 4:
        return _default_egg_dict()

    cq_arr = np.asarray(cq_degg_list, dtype=np.float64)
    cq_35_arr = np.asarray(cq_thresh_list, dtype=np.float64)
    p_arr = np.asarray(periods_sec, dtype=np.float64)
    a_arr = np.asarray(cycle_amps, dtype=np.float64)

    cq_mean = float(np.mean(cq_arr))
    oq_mean = float(1.0 - cq_mean)
    cq_sd = float(np.std(cq_arr))
    # Cycle-to-cycle Contact Quotient Perturbation (CQP, %)
    cqp_pct = float((np.mean(np.abs(np.diff(cq_arr))) / (cq_mean + 1e-8)) * 100.0)

    # EGG Jitter (%) and EGG Shimmer (%)
    jitter_egg = float((np.mean(np.abs(np.diff(p_arr))) / (np.mean(p_arr) + 1e-8)) * 100.0)
    shimmer_egg = float((np.mean(np.abs(np.diff(a_arr))) / (np.mean(a_arr) + 1e-8)) * 100.0)

    return {
        "egg_cq": cq_mean,
        "egg_cq_thresh35": float(np.mean(cq_35_arr)),
        "egg_oq": oq_mean,
        "egg_cqp_pct": cqp_pct,
        "egg_cq_sd": cq_sd,
        "egg_sq": float(np.median(sq_egg_list)) if sq_egg_list else 1.0,
        "egg_r_degg": float(np.median(r_degg_list)),
        "egg_degg_norm": float(np.median(degg_norm_list)),
        "egg_f0_hz": float(1.0 / np.mean(p_arr)),
        "egg_jitter_pct": jitter_egg,
        "egg_shimmer_pct": shimmer_egg,
        "egg_n_cycles": float(len(cq_degg_list)),
    }


def _default_egg_dict() -> Dict[str, float]:
    return {
        "egg_cq": np.nan,
        "egg_cq_thresh35": np.nan,
        "egg_oq": np.nan,
        "egg_cqp_pct": np.nan,
        "egg_cq_sd": np.nan,
        "egg_sq": np.nan,
        "egg_r_degg": np.nan,
        "egg_degg_norm": np.nan,
        "egg_f0_hz": np.nan,
        "egg_jitter_pct": np.nan,
        "egg_shimmer_pct": np.nan,
        "egg_n_cycles": 0.0,
    }
