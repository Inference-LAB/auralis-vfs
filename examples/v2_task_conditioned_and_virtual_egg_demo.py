"""
Auralis-VFS v2.0 Quickstart & Clinical Usage Demonstration
==========================================================
Demonstrates:
1. Task-Conditioned Centroid Calibration (Score_TC) across modal and glissando tasks.
2. Within-Speaker Phonatory Stress Index (PSI) tracking dynamic pitch-loading breakdown.
3. Hardware-Free Virtual Electroglottography (Virtual EGG) biomarker reconstruction.
"""

import numpy as np
import auralis
from auralis import (
    score_v2,
    score_task_conditioned,
    compute_psi,
    predict_virtual_egg,
    score_audio,
    score_waveform
)

def run_demo():
    print("==================================================")
    print("Auralis-VFS v2.0 Clinical Voice Analysis Demo")
    print("==================================================")

    # Generate synthetic 16 kHz audio signals for demonstration
    fs = 16000
    duration_sec = 5.0
    t = np.linspace(0, duration_sec, int(fs * duration_sec), endpoint=False)
    
    # 1. Comfortable modal vowel /a/ (Habitual pitch ~130 Hz)
    modal_audio = 0.5 * np.sin(2 * np.pi * 130 * t) + 0.1 * np.random.randn(len(t))
    
    # 2. Dynamic pitch-glissando /a/ (Sweeping from 100 Hz to 300 Hz and back)
    f_inst = 100 + 200 * (1 - np.abs(np.linspace(-1, 1, len(t))))
    glissando_audio = 0.5 * np.sin(2 * np.pi * np.cumsum(f_inst) / fs) + 0.1 * np.random.randn(len(t))

    print("\n--- 1. Evaluating Modal Vowel Phonation (/a/_n) ---")
    res_modal = score_v2(modal_audio, task="a_n")
    print(f"Task-Conditioned Strain Score (S_TC): {res_modal['task_conditioned_score']:.2f} / 100")
    print(f"Uncalibrated v1.0 Score:              {res_modal['v1_uncalibrated_score']:.2f} / 100")
    print("Reconstructed Virtual EGG Biomarkers (Audio-Only):")
    for k, v in res_modal["virtual_egg_biomarkers"].items():
        print(f"  - {k}: {v:.4f}")

    print("\n--- 2. Evaluating Dynamic Pitch-Glissando Phonation (/a/_lhl) ---")
    res_gliss = score_v2(
        glissando_audio,
        task="a_lhl",
        baseline_modal_waveform=modal_audio
    )
    print(f"Task-Conditioned Strain Score (S_TC): {res_gliss['task_conditioned_score']:.2f} / 100")
    print(f"Within-Speaker Phonatory Stress Index (PSI): {res_gliss.get('psi_score', 0.0):.2f}")
    print("  (Normative healthy PSI: ~14.12; Pathological collapse / paresis PSI: >20.0)")

    print("\nClinical demo completed successfully!")

if __name__ == "__main__":
    run_demo()
