# SSVEP-BCI Methods Comparison Tables

Compiled from the 16 reviewed research papers and our verified `FB-DNN` experimental run on the **Wang et al. (2017)** 40-class Tsinghua SSVEP Benchmark dataset.

---

## 1. Training-Free / Classical Signal-Processing Methods

| Method (Paper) | Dataset(s) | Reported Accuracy / ITR | Resources Required | Time (Colab) | Advantages | Disadvantages |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CCA** *(Wang et al., 2017)* | Benchmark (40 tgt, 35 subj) | Lower than FBCCA (baseline) | CPU only (~1 GB RAM), **zero training** | Seconds–1 min | Zero calibration, simple math, very interpretable | Weak on short windows (<1 s) and noisy trials |
| **FBCCA** *(Wang et al., 2017)* | Benchmark (40 tgt, 35 subj) | Peak ITR **68.99** (2 s shift) / **117.75** bits/min (0.55 s shift) | CPU only (~1–2 GB RAM), **zero training** | ~1–2 min | Strong training-free baseline, uses harmonics | Fixed rule; can't adapt to individual subjects |
| **SVD-FBCCA** *(Nielsen et al., 2026)* | Benchmark (40 tgt, 35 subj, 9 ch) | **95.38% peak**, 79.4% mean, **112.57 bits/min** at 1.14 s | CPU only (~2 GB RAM), **zero training** | ~1–3 min | Simple $r=5$ SVD denoising (~92% energy), beats CCA/FBCCA | Fixed rank cutoff; not deep learning; tested on 1 dataset |
| **Ensemble TRCA** *(Xu et al., 2020)* | Hybrid P300+SSVEP (108 tgt, 20 subj) | **81.67%**, **172.46 bits/min** online (1.7 s) | CPU only, **needs calibration trials** | Seconds–minutes | Very high online speed in subject-dependent mode | Needs per-user calibration; more complex hybrid paradigm |
| **Cross-Subject TL** *(Zhang et al., 2023)* | Benchmark (40 tgt) & 12-class (9 ch) | **89.98%** (40-class), **94.61%** (12-class) | CPU only, uses source + few target blocks | Minutes | Cuts required calibration blocks significantly | Not fully zero-shot; still needs target blocks |
| **AFT-DC (EEMD + FBCCA-DC)** *(Ding et al., 2024)* | Own (9 tgt, 15 subj, 32 ch) | **94.89%**, **62.47 bits/min** (1.299 s avg) | CPU only, needs frontal electrodes | Minutes | Dynamic early stopping (+17.4% acc vs fixed) | Requires subject-specific ARR calibration + extra frontal sensors |

---

## 2. Deep Learning Methods (CNNs, Transformers, Zero-Shot, Mamba)

| Method (Paper) | Dataset(s) | Reported Accuracy / ITR | Resources Required | Training Time (Colab T4) | Advantages | Disadvantages |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Shallow PRNN** *(Jayarathne et al., 2023)* | Own (4 tgt, 5 subj, 3–16 ch) | **96.7%** (16 ch), 86.7–91.7% (3–8 ch) | CPU easily (<1 GB) | <1 min | Tiny network, easy math | Only 4 LED targets, 5 subjects, slow **6 s** windows |
| **4-Layer Compact CNN** *(Lei et al., 2023)* | IMUT (4 tgt, 20 subj) | 77.88% (0.5 s) → **95.86%** (3.0 s), max **183.05 bits/min** | CPU / light GPU (<2 GB) | ~1–3 min | Simple CNN with BN, ReLU, dropout | Only 4 targets; small private dataset |
| **FB-DNN v1 — Stage 1 Global** *(Our Run)* | Benchmark (40 tgt, 34 subj, 9 ch, 1.0 s) | **76.84% Test** (`76.76%` Val), **132.68 bits/min** | T4 GPU, 9 ch only | ~1–5 min (T4) | Fast, stable, tiny (~3 MB), layer-by-layer explainable | Lower than 2-stage fine-tuned accuracy |
| **FB-DNN v2 — 2-Stage Fine-Tuned** *(Our Best Run!)* | Benchmark (40 tgt, 34 subj, 9 ch, 1.5 s) | **90.44% Test** (`86.25%` S1, **95.25%** on S01–S10), **0.9042 F1**, **130.86 bpm** | T4 GPU, 9 ch only | **~4.5 min total (T4)** | **Publication-grade accuracy, low latency (`0.05 ms`), full spectral/spatial XAI** | Needs brief per-user calibration blocks |
| **FB-DNN — 2-Stage** *(Guney et al., 2022)* | Benchmark & BETA (105 subj, 40 tgt) | **265.23** (Benchmark) & **196.59 bits/min** (BETA) at 0.4 s | GPU (4–16 GB VRAM), **per-user fine-tuning** | ~10–30 min (T4) | **Top SOTA speed/ITR**, ~8 ms inference, proven on 105 subj | Needs Stage-2 per-user calibration/fine-tuning |
| **FB-tCNN** *(Ding et al., 2021)* | Own (7 subj) & Lee (54 subj, 8–9 ch) | **88.36%** / 77.78–79.21% at 0.2 s; up to **596.86 bits/min** | GPU (~4–8 GB VRAM) | ~5–15 min (T4) | Best for **ultra-short windows (0.2 s)** & async timing | Small own cohort (4 tgt); tuned to target freq range |
| **C-CNN-SVM** *(Li et al., 2024)* | Lab (9 tgt, 10 subj, 8 ch, 2.0 s) | **93.86%** (10-fold CV) | Light GPU / CPU | ~2–5 min | Complex FFT (Re+Im) preserves phase cues | Modest 10-subj dataset; longer 2 s window |
| **GZSL (3-Branch CNN+TCN)** *(Wang et al., 2023)* | Benchmark & BETA (40 tgt: 32 seen / 8 unseen) | **85.49%** at 1.0 s (Benchmark), 72.91% (BETA) | GPU (8–16 GB VRAM) | ~20–45 min (T4) | **Zero-shot** on unseen frequencies | Complex architecture; trails supervised accuracy |
| **LOSO FFT + RBF-SVM** *(Wiszniewski et al., 2025)* | Own LED (3 tgt, 15 subj, Oz only) | **78.49% LOSO** (81.65% w/ 30% cal) | CPU only | <1 min | Subject-independent + **SHAP XAI** | Single channel, only 3 frequencies, no ITR |
| **FB-Conv-Trans2** *(Chen & Cao, 2025)* | Benchmark & BETA (40 tgt, 9 ch) | **86.00% / 239.54 bpm** (1.0 s), **90.88%** (1.2 s) | GPU (8–16 GB VRAM), ~711k params | ~10–25 min (T4) | Strong **Transformer** accuracy with 4 sub-bands | Harder to tune/explain than CNN; short 4-page paper |
| **PFT (SSL + TTT)** *(Duan et al., 2025)* | Benchmark (40 tgt) & UCSD (12 tgt) | **+1.3%** (40-class) / **+1.7%** (12-class) gain | GPU (8–16 GB VRAM) | +15–30 min extra | Plug-and-play BatchNorm Test-Time Training | Modest absolute gain; extra multi-stage overhead |
| **CNN-Mamba** *(Xie et al., 2026)* | Benchmark & BETA (2.0 s) | **89.44%**, **136.09 bits/min** on BETA | GPU (8–16 GB VRAM) | ~15–30 min (T4) | Linear-complexity Mamba SSM for long windows | Very new, fewer ablations, harder to explain/implement |
