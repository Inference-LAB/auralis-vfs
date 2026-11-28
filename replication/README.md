# Experimental Replication: Auralis-VFS v2.0 & ECAPA-TDNN-VHE

This directory contains the end-to-end experimental replication pipeline for the *Journal of Voice* study:

**"From Perceptual Strain to Glottal Contact Mechanics: Electroglottographic Grounding, Dynamic Pitch-Loading Calibration, and Cross-Modal Distillation of Contrastive Vocal Health Embeddings Across Laryngeal Pathologies"**

---

## Pipeline Overview

1. **`svd_acquisition.py`**:
   - Downloads and organizes the open-access Saarbrücken Voice Database (SVD; Zenodo: `16874898`).
   - Pairs simultaneous 50 kHz microphone audio and 50 kHz dual-electrode electroglottographic (EGG) waveforms across 222 unique speakers (1,110 bimodal recordings).
   - Stratifies speakers into 5 clinical cohorts: Healthy Controls, Hyperfunctional Dysphonia, Hypofunctional Dysphonia / Phonasthenia, Benign Structural Mass Lesions (polyps, nodules, Reinke's edema), and Neurogenic Recurrent Laryngeal Nerve (RLN) Paralysis.

2. **`egg_biomechanics.py`**:
   - Applies 4th-order zero-phase bandpass filtering (45–4500 Hz) and Savitzky-Golay polynomial differentiation to extract cycle-resolved physical contact parameters:
     - Contact Quotient ($CQ$) using 35% amplitude threshold and dEGG extrema.
     - Open Quotient ($OQ = 1 - CQ$).
     - Contact Quotient Perturbation ($CQP$, %).
     - EGG Speed Quotient ($SQ_{\text{EGG}}$).
     - Derivative Peak Ratio ($R_{\text{dEGG}}$).
     - Normalized Peak Closure Sharpness ($dEGG_{\text{norm}}$).
     - Fundamental frequency ($F_0$), jitter, and shimmer from EGG.

3. **`acoustic_and_vhe_features.py`**:
   - Extracts traditional clinical acoustic phonetography metrics via Praat/Parselmouth (CPPS, jitter, shimmer, HNR, H1-H2, Alpha Ratio).
   - Passes 16 kHz resampled audio through the frozen `ECAPA-TDNN-VHE` encoder to produce 192-dimensional $L_2$-normalized vocal health embeddings $\mathbf{e}$.

4. **`run_experiments.py`**:
   - **Experiment 1A**: Demonstrates the phonatory task manifold shift and computes Task-Conditioned Centroids $\mathbf{C}_h^{(t)}$ across modal, low, high, glissando, and connected speech.
   - **Experiment 1B**: Evaluates physical EGG contact biomechanics across cohorts via ANOVA and Kruskal-Wallis tests.
   - **Experiment 1C**: Runs Canonical Correlation Analysis (CCA; dominant $r = 0.8586, p < .0001$) and 5-fold cross-validated out-of-fold Virtual EGG probing with partial correlations controlling for sex, age, and $F_0$.
   - **Experiment 2**: Computes within-speaker pitch-loading stress trajectories and the modal-anchored Phonatory Stress Index ($PSI$).
   - **Experiment 3**: Trains and evaluates the progressive 7-tier diagnostic ablation benchmark (M1–M7) across binary screening, 3-class etiological differentiation, and 5-class differential diagnosis.

---

## Replication Quickstart

```bash
# 1. Install dependencies
pip install -r ../requirements.txt
pip install parselmouth praat-parselmouth scikit-learn

# 2. Extract features from SVD corpus
python svd_acquisition.py
python egg_biomechanics.py
python acoustic_and_vhe_features.py

# 3. Run all experiments and benchmark tables
python run_experiments.py
```
