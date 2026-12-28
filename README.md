# Explainable Deep Learning Based SSVEP Classification for BCI (`FB-DNN`)

A complete, fast, reliable, and explainable Brain-Computer Interface (BCI) project decoding **40-target Steady-State Visual Evoked Potentials (8.0–15.8 Hz)** from the **Wang et al. (2017) Tsinghua Benchmark Dataset** using a **Filter-Bank Compact DNN (`FB-DNN`)** inspired by **Guney, Oblokulov, & Ozkan (2022)**.

## Quick Start (3 Steps)

### Step 1: Train on Google Colab Free GPU
1. Upload [`notebooks/ssvep_fb_dnn_v2_high_acc_colab.ipynb`](notebooks/ssvep_fb_dnn_v2_high_acc_colab.ipynb) to [Google Colab](https://colab.research.google.com/). *(The earlier `1.0 s` single-stage baseline is also kept in [`notebooks/ssvep_fb_dnn_colab.ipynb`](notebooks/ssvep_fb_dnn_colab.ipynb).)*
2. Select **`Runtime → Change runtime type → T4 GPU`**.
3. Run all cells (`Runtime → Run all`).
   - Downloads **Wang et al. (2017)** via MOABB (34 subjects, 40 targets, 8,160 trials).
   - Trains **`FB-DNN v2`** (`1.5 s` phase-aligned window, Stage-1 global + Stage-2 per-subject fine-tuning).
   - Automatically downloads **`ssvep_fb_dnn_v2_outputs.zip`**.

### Step 2: Unzip Colab Outputs Locally
Unzip `ssvep_fb_dnn_v2_outputs.zip` directly into this project root so these files appear:
```text
checkpoints/fb_dnn_best.pt
checkpoints/fb_dnn_stage1_best.pt
checkpoints/subjects/fb_dnn_S01.pt .. fb_dnn_S10.pt
data/results/metrics.json
data/results/training_history.csv
data/results/confusion_matrix.npy
data/results/per_subject_acc.npy
data/results/per_subject_stage1_acc.npy
data/demo_cache/demo_trials.npz
```

### Step 3: Launch the Interactive Demo UI
```powershell
streamlit run app/streamlit_app.py
```
*(You can also run the app **before** training — it starts in Preview Mode using synthetic SSVEP trials so you can verify everything immediately!)*

---

## Project Structure
```text
├── configs/config.yaml                # Dataset, filter bands, split & model hyperparameters
├── notebooks/
│   ├── ssvep_fb_dnn_v2_high_acc_colab.ipynb # Primary Colab notebook (v2: 1.5 s, 2-stage fine-tuning)
│   └── ssvep_fb_dnn_colab.ipynb             # Baseline Colab notebook (v1: 1.0 s, Stage-1 global)
├── src/
│   ├── preprocess.py                  # 9 occipital channels, +0.14 s offset, 3-band Chebyshev filter bank
│   ├── model.py                       # FB-DNN PyTorch architecture (Guney et al., 2022 inspired)
│   ├── metrics.py                     # Accuracy, Macro-F1, Wolpaw ITR, confusion matrix
│   └── xai.py                         # Integrated Gradients spectral, channel, sub-band & time XAI
├── app/streamlit_app.py               # 3-page interactive UI (Overview, XAI Lab, 40-Target Speller)
└── requirements.txt
```

## Verified Results (Unseen Block 6 — 34 Subjects, 40 Targets)
| Version | Window | Training | Test Accuracy | Macro-F1 | Wolpaw ITR |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`FB-DNN v1`** | `1.0 s` | Stage-1 Global | `76.84%` *(Val: 76.76%)* | `0.7673` | **`132.68 bits/min`** |
| **`FB-DNN v2` Stage 1** | `1.5 s` | Global (Phase-Aligned) | **`86.25%`** *(Val: 86.84%)* | — | `120.53 bits/min` |
| **`FB-DNN v2` Stage 2** | `1.5 s` | **+ Per-Subject Fine-Tuning** | **`90.44%`** | **`0.9042`** | **`130.86 bits/min`** |

- **Inference Latency:** `~0.05 ms / trial`
- **Learned Sub-Band Weights (`v2`):** `[0.6634, 0.2410, 0.0957]` *(decaying $f_0 \to 2f_0 \to 3f_0$ harmonics)*
- **Per-Subject Std (`v2`):** `14.20%` (down from `20.63%` in `v1`)

## Key References
- **Wang, Y. et al. (2017).** *A Benchmark Dataset for SSVEP-Based Brain-Computer Interfaces.* IEEE TNSRE.
- **Guney, O. B., Oblokulov, M., & Ozkan, H. (2022).** *A Deep Neural Network for SSVEP-Based Brain-Computer Interfaces.* IEEE TBME.
- **Nielsen, Ploug, & Puthusserypady (2026).** *A Comparative Analysis of SVD-Enhanced FBCCA for High-Speed SSVEP-BCI Communication.*
- **Wiszniewski et al. (2025).** *Classification of SSVEP Using a Subject-Independent Approach for BCI Applications.*
