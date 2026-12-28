"""Interactive 4-page Streamlit Demo UI for Explainable SSVEP-BCI (FB-DNN)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.metrics import compute_itr
from src.model import build_model_from_config
from src.preprocess import (
    build_filter_bank,
    compute_psd,
    default_target_freqs,
    generate_synthetic_ssvep_trial,
    load_config,
    preprocess_trial,
)
from src.xai import explain_trial

st.set_page_config(
    page_title="SSVEP-BCI Explorer (FB-DNN)",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def get_config() -> dict:
    return load_config(ROOT_DIR / "configs" / "config.yaml")


@st.cache_resource
def load_model_and_status(cfg: dict):
    model = build_model_from_config(cfg)
    ckpt_path = ROOT_DIR / cfg["paths"]["checkpoint"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_trained = ckpt_path.exists()
    if is_trained:
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, device, is_trained, ckpt_path


@st.cache_resource
def load_subject_model(cfg: dict, subj: int):
    """Load Stage-2 fine-tuned checkpoint for `subj` if available."""
    ckpt = ROOT_DIR / "checkpoints" / "subjects" / f"fb_dnn_S{subj:02d}.pt"
    if not ckpt.exists():
        return None
    m = build_model_from_config(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m.load_state_dict(torch.load(ckpt, map_location=device))
    m.to(device)
    m.eval()
    return m


@st.cache_data
def load_results_and_cache(cfg: dict):
    metrics_path = ROOT_DIR / cfg["paths"]["metrics"]
    history_path = ROOT_DIR / cfg["paths"]["history"]
    cm_path = ROOT_DIR / cfg["paths"]["confusion_matrix"]
    ps_path = ROOT_DIR / cfg["paths"]["per_subject_acc"]
    ps_s1_path = ROOT_DIR / "data" / "results" / "per_subject_stage1_acc.npy"
    cache_path = ROOT_DIR / cfg["paths"]["demo_cache"]

    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
    history = pd.read_csv(history_path) if history_path.exists() else None
    cm = np.load(cm_path) if cm_path.exists() else None
    per_subj = np.load(ps_path) if ps_path.exists() else None
    per_subj_s1 = np.load(ps_s1_path) if ps_s1_path.exists() else None
    cache = None
    if cache_path.exists():
        raw = np.load(cache_path, allow_pickle=False)
        cache = {
            "X": raw["X"],
            "y": raw["y"],
            "subjects": raw["subjects"],
            "freqs": raw["freqs"],
            "channel_names": [str(c) for c in raw["channel_names"]],
            "fs": int(raw["fs"]),
        }
    return metrics, history, cm, per_subj, per_subj_s1, cache


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_freqs(cfg: dict, metrics: dict | None, cache: dict | None) -> np.ndarray:
    if cache is not None and "freqs" in cache:
        return np.asarray(cache["freqs"], dtype=np.float32)
    if metrics is not None and "target_freqs_hz" in metrics:
        return np.asarray(metrics["target_freqs_hz"], dtype=np.float32)
    return default_target_freqs(
        cfg["data"]["freq_start"], cfg["data"]["freq_step"], cfg["data"]["num_classes"]
    )


def plot_spectral_xai(
    freqs_psd: np.ndarray,
    power_psd: np.ndarray,
    freqs_ig: np.ndarray,
    spec_rel: np.ndarray,
    target_freq: float,
    pred_freq: float,
):
    fig, ax1 = plt.subplots(figsize=(8.2, 3.5))
    psd_norm = power_psd / (np.max(power_psd) + 1e-12)
    ax1.fill_between(freqs_psd, 0, psd_norm, color="#4C78A8", alpha=0.22, label="Raw PSD (normalized)")
    ax1.plot(freqs_psd, psd_norm, color="#4C78A8", linewidth=1.2)
    ax1.plot(freqs_ig, spec_rel, color="#E45756", linewidth=2.0, label="XAI Spectral Relevance (IG)")

    # Mark harmonics f0, 2f0, 3f0 of true target
    for k, ls in [(1, "--"), (2, ":"), (3, "-.")]:
        hf = k * target_freq
        if hf <= 50.0:
            ax1.axvline(hf, color="#2CA02C", linestyle=ls, linewidth=1.2, alpha=0.85,
                        label=f"True {k}f0 ({hf:.1f} Hz)")
    if abs(pred_freq - target_freq) > 0.05:
        ax1.axvline(pred_freq, color="#F58518", linestyle="--", linewidth=1.5,
                    label=f"Predicted f0 ({pred_freq:.1f} Hz)")

    ax1.set_xlim(5, 50)
    ax1.set_ylim(0, 1.08)
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("Normalized Magnitude")
    ax1.set_title("Spectral Explainability: Does FB-DNN Lock onto f0, 2f0, 3f0?")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def plot_channel_and_subband(ch_names: list[str], ch_rel: np.ndarray, global_ch: np.ndarray,
                             sb_attr: np.ndarray, sb_w: np.ndarray, subbands: list[list[float]]):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))

    # Left: 9 occipital electrodes
    x = np.arange(len(ch_names))
    w = 0.38
    axes[0].bar(x - w / 2, ch_rel * 100, width=w, color="#E45756", label="This Trial (IG)")
    axes[0].bar(x + w / 2, global_ch * 100, width=w, color="#4C78A8", label="Learned Global Weights")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ch_names, fontsize=8)
    axes[0].set_ylabel("Relative Importance (%)")
    axes[0].set_title("Occipital Electrode Relevance")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Right: 3 harmonic sub-bands
    labels = [f"B{i+1}: {int(lo)}-{int(hi)} Hz" for i, (lo, hi) in enumerate(subbands)]
    xs = np.arange(len(labels))
    axes[1].bar(xs - w / 2, sb_attr * 100, width=w, color="#54A24B", label="This Trial (IG)")
    axes[1].bar(xs + w / 2, sb_w * 100, width=w, color="#72B7B2", label="Learned Layer Weights")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Contribution (%)")
    axes[1].set_title("Harmonic Sub-Band Importance")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Load state
# ---------------------------------------------------------------------------
cfg = get_config()
model, device, is_trained, ckpt_path = load_model_and_status(cfg)
metrics, history, cm, per_subj, per_subj_s1, cache = load_results_and_cache(cfg)
target_freqs = get_freqs(cfg, metrics, cache)
ch_names = cfg["data"]["channel_names"]
fs = cfg["data"]["sampling_rate"]
subbands = cfg["data"]["subbands"]
speller_keys = cfg["data"]["speller_keys"]

# Sidebar
st.sidebar.title("🧠 SSVEP-BCI Explorer")
st.sidebar.caption("Explainable Deep Learning (`FB-DNN`) on Wang et al. (2017)")

page = st.sidebar.radio(
    "Navigate",
    [
        "1. Overview & Results",
        "2. Live Trial Classifier & XAI",
        "3. 40-Target SSVEP Speller",
    ],
)

st.sidebar.divider()
if is_trained and cache is not None:
    st.sidebar.success("Loaded trained `fb_dnn_best.pt` + real test trials.")
elif is_trained:
    st.sidebar.warning("Model loaded, but `demo_trials.npz` missing (using synthetic trials).")
else:
    st.sidebar.info(
        "**Preview Mode** — unzip `ssvep_fb_dnn_v2_outputs.zip` from Colab into the project "
        "root to load trained weights & real EEG trials."
    )
st.sidebar.caption(f"Device: `{device}` | Params: `{model.count_parameters():,}`")


# ---------------------------------------------------------------------------
# PAGE 1: Overview & Results
# ---------------------------------------------------------------------------
if page == "1. Overview & Results":
    st.title("Explainable Deep Learning Based SSVEP Classification (`FB-DNN`)")
    st.markdown(
        "A fast, reliable, and interpretable **Brain-Computer Interface (BCI)** decoder for "
        "**40-target Steady-State Visual Evoked Potentials (8.0–15.8 Hz)** on the "
        "**Wang et al. (2017) Tsinghua Benchmark Dataset**."
    )

    if metrics is not None:
        win_s = metrics.get("window_sec", 1.5)
        shift_s = metrics.get("gaze_shift_sec", 0.5)
        s1_delta = (
            f"+{metrics['test_acc_pct'] - metrics['stage1_test_acc_pct']:.2f}% vs S1 ({metrics['stage1_test_acc_pct']:.2f}%)"
            if "stage1_test_acc_pct" in metrics
            else f"Val {metrics['best_val_acc_pct']:.2f}%"
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test Accuracy (Block 6)", f"{metrics['test_acc_pct']:.2f}%", s1_delta)
        c2.metric("Macro-F1 Score", f"{metrics['test_macro_f1']:.4f}")
        c3.metric(f"Wolpaw ITR ({win_s:.1f} s + {shift_s:.1f} s)", f"{metrics['test_itr_bits_per_min']:.1f} bits/min")
        c4.metric("Inference Latency", f"{metrics['latency_ms_per_trial']:.2f} ms/trial",
                  f"{metrics['num_params']:,} params")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Classes / Targets", "40 (8.0–15.8 Hz)")
        c2.metric("Subjects", f"{cfg['data']['num_subjects']} (Wang 2017)")
        c3.metric("Window / Offset", f"{cfg['data']['window_sec']:.1f} s (+{cfg['data']['visual_latency_sec']:.2f} s)")
        c4.metric("Trainable Params", f"{model.count_parameters():,}")
        st.info(
            "Run `notebooks/ssvep_fb_dnn_v2_high_acc_colab.ipynb` in Google Colab (T4 GPU), "
            "then unzip `ssvep_fb_dnn_v2_outputs.zip` here to populate real training metrics, "
            "curves, and the confusion matrix."
        )

    st.subheader("Why Every Design Choice Was Made")
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        st.markdown("**1. 9 Occipital Channels**\n`Pz, PO5..PO6, O1, Oz, O2` sit directly over the visual cortex. Cuts eye-blink artifacts & speeds training ~7×.")
    with e2:
        st.markdown("**2. +0.14 s Latency Offset**\nWang et al. (2017) measured human visual response latency at **136.9 ± 18.4 ms**. Cropping skips pre-steady-state noise.")
    with e3:
        st.markdown("**3. 3 Harmonic Sub-Bands**\n`6–50`, `14–50`, `22–50` Hz zero-phase Chebyshev filters isolate $f_0$, $2f_0$, and $3f_0$ without distorting JFPM phase.")
    with e4:
        st.markdown("**4. `FB-DNN` (Guney 2022)**\nCompact, stable, fast CNN where every layer maps to brain physiology: harmonics → electrodes → frequency filters → 40 classes.")

    if history is not None and cm is not None:
        st.divider()
        left, right = st.columns(2)
        with left:
            st.subheader("Training & Validation Curves")
            fig, ax = plt.subplots(figsize=(6.2, 3.8))
            ax.plot(history["epoch"], history["train_acc"] * 100, label="Train Accuracy", linewidth=2)
            ax.plot(history["epoch"], history["val_acc"] * 100, label="Val Accuracy (Block 5)", linewidth=2)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Accuracy (%)")
            ax.grid(alpha=0.25)
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with right:
            st.subheader("40-Class Confusion Matrix (Unseen Block 6)")
            fig, ax = plt.subplots(figsize=(6.2, 3.8))
            im = ax.imshow(cm, cmap="Blues", aspect="auto")
            ax.set_xlabel("Predicted Class (0–39)")
            ax.set_ylabel("True Class (0–39)")
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    if per_subj is not None:
        st.subheader("Per-Subject Test Accuracy (All 34 Subjects)")
        fig, ax = plt.subplots(figsize=(10.5, 3.2))
        subjs = np.arange(1, len(per_subj) + 1)
        if per_subj_s1 is not None and len(per_subj_s1) == len(per_subj):
            ax.bar(subjs - 0.2, per_subj_s1 * 100, width=0.4, color="#4C78A8",
                   label=f"Stage 1 Global ({per_subj_s1.mean()*100:.2f}%)")
            ax.bar(subjs + 0.2, per_subj * 100, width=0.4, color="#54A24B",
                   label=f"Stage 2 Fine-Tuned ({per_subj.mean()*100:.2f}%)")
        else:
            ax.bar(subjs, per_subj * 100, color="#4C78A8", label=f"Mean: {per_subj.mean()*100:.2f}%")
        ax.axhline(float(per_subj.mean() * 100), color="#E45756", linestyle="--",
                   label=f"Stage 2 Mean: {per_subj.mean()*100:.2f}%")
        ax.set_xticks(subjs)
        ax.set_xlabel("Subject ID")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ---------------------------------------------------------------------------
# PAGE 2: Live Trial Classifier & XAI
# ---------------------------------------------------------------------------
elif page == "2. Live Trial Classifier & XAI":
    st.title("Live Trial Classifier & Explainability (XAI)")
    st.markdown(f"Inspect how **`FB-DNN`** classifies a single {cfg['data']['window_sec']:.1f} s EEG trial and verify it focuses on the **correct stimulus frequency ($f_0, 2f_0, 3f_0$)** and **occipital cortex**.")

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1.2, 1.4, 1.0])
    if cache is not None:
        avail_subjs = sorted(set(int(s) for s in cache["subjects"]))
        with col_ctrl1:
            sel_subj = st.selectbox("Test Subject (Unseen Block 6)", avail_subjs)
        with col_ctrl2:
            cls_options = [f"{i:02d} — {target_freqs[i]:.1f} Hz (Key: {speller_keys[i]})" for i in range(len(target_freqs))]
            sel_label = st.selectbox("True Target Frequency", cls_options)
            sel_cls = int(sel_label.split(" — ")[0])
        with col_ctrl3:
            ig_steps = st.slider("XAI Smoothness (IG steps)", 8, 48, 24, step=8)
        idx = np.where((cache["subjects"] == sel_subj) & (cache["y"] == sel_cls))[0]
        trial_x = cache["X"][idx[0]]
        data_source = f"Real EEG — Subject {sel_subj:02d}, Block 6"
    else:
        with col_ctrl1:
            snr_db = st.slider("Synthetic Trial SNR (dB)", -4.0, 8.0, 2.0, step=1.0)
        with col_ctrl2:
            cls_options = [f"{i:02d} — {target_freqs[i]:.1f} Hz (Key: {speller_keys[i]})" for i in range(len(target_freqs))]
            sel_label = st.selectbox("Simulated Target Frequency", cls_options, index=10)
            sel_cls = int(sel_label.split(" — ")[0])
        with col_ctrl3:
            ig_steps = st.slider("XAI Smoothness (IG steps)", 8, 48, 24, step=8)
        rng = np.random.default_rng(seed=sel_cls + int((snr_db + 10) * 10))
        raw_syn = generate_synthetic_ssvep_trial(
            freq_hz=float(target_freqs[sel_cls]),
            phase_rad=(sel_cls % 4) * 0.5 * np.pi,
            fs=fs, window_sec=cfg["data"]["window_sec"], snr_db=snr_db, rng=rng,
        )
        sos = build_filter_bank(subbands, fs=fs)
        trial_x = preprocess_trial(raw_syn, fs=fs, cue_offset_sec=0.0, visual_latency_sec=0.0,
                                   window_sec=cfg["data"]["window_sec"], sos_filters=sos)
        data_source = f"Synthetic Preview (SNR={snr_db:.0f} dB)"

    active_model = model
    if cache is not None:
        sm = load_subject_model(cfg, sel_subj)
        if sm is not None:
            active_model = sm
            data_source += " | Stage-2 Fine-Tuned Model"

    t0 = time.perf_counter()
    xai = explain_trial(active_model, trial_x, fs=fs, steps=ig_steps, device=device)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_cls = xai["predicted_class"]
    true_freq = float(target_freqs[sel_cls])
    pred_freq = float(target_freqs[pred_cls])
    is_correct = pred_cls == sel_cls

    st.caption(f"Source: **{data_source}** | XAI + inference time: `{latency_ms:.1f} ms`")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("True Target", f"{true_freq:.1f} Hz", f"Key: {speller_keys[sel_cls]}")
    m2.metric("Predicted Target", f"{pred_freq:.1f} Hz", f"Key: {speller_keys[pred_cls]}")
    m3.metric("Confidence", f"{xai['confidence']*100:.1f}%")
    m4.metric("Result", "Correct" if is_correct else "Misclassified")

    # Spectral XAI plot
    f_psd, p_psd = compute_psd(trial_x[0], fs=fs, fmax=50.0)
    st.pyplot(plot_spectral_xai(f_psd, p_psd, xai["freqs_hz"], xai["spectral_relevance"], true_freq, pred_freq))

    # Electrode + Sub-band charts
    st.pyplot(plot_channel_and_subband(
        ch_names, xai["channel_relevance"], xai["global_channel_weights"],
        xai["subband_attribution"], xai["subband_weights"], subbands
    ))

    # Filtered EEG & temporal saliency
    st.subheader("Band 1 EEG Waveform (Oz) & Temporal Saliency")
    t_axis = np.arange(trial_x.shape[-1]) / fs
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 3.6), sharex=True)
    oz_idx = ch_names.index("Oz") if "Oz" in ch_names else 0
    axes[0].plot(t_axis, trial_x[0, oz_idx], color="#4C78A8", linewidth=1.2)
    axes[0].set_ylabel("Oz (z-score)")
    axes[0].grid(alpha=0.25)
    axes[1].fill_between(t_axis, 0, xai["time_saliency"], color="#E45756", alpha=0.4)
    axes[1].plot(t_axis, xai["time_saliency"], color="#E45756", linewidth=1.4)
    axes[1].set_xlabel(f"Time inside {cfg['data']['window_sec']:.1f} s window (s)")
    axes[1].set_ylabel("Saliency")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Top-5 predictions
    st.subheader("Top-5 Class Probabilities")
    top5 = np.argsort(xai["probs"])[::-1][:5]
    top_df = pd.DataFrame({
        "Class": top5,
        "Key": [speller_keys[i] for i in top5],
        "Frequency (Hz)": [f"{target_freqs[i]:.1f}" for i in top5],
        "Probability (%)": [round(float(xai["probs"][i] * 100), 2) for i in top5],
    })
    st.dataframe(top_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 3: Interactive 40-Target SSVEP Speller
# ---------------------------------------------------------------------------
elif page == "3. 40-Target SSVEP Speller":
    st.title("Interactive 40-Target SSVEP Speller")
    st.markdown(
        "Click any key below to simulate gazing at that target frequency. The app replays a "
        f"**{cfg['data']['window_sec']:.1f} s EEG trial** for that key, classifies it with **`FB-DNN`**, and types the predicted character."
    )

    if "typed_text" not in st.session_state:
        st.session_state.typed_text = ""
    if "speller_hits" not in st.session_state:
        st.session_state.speller_hits = 0
    if "speller_total" not in st.session_state:
        st.session_state.speller_total = 0
    if "last_event" not in st.session_state:
        st.session_state.last_event = None

    top_bar1, top_bar2 = st.columns([3, 1])
    with top_bar1:
        if cache is not None:
            avail_subjs = sorted(set(int(s) for s in cache["subjects"]))
            sp_subj = st.selectbox("Replay Subject (Unseen Block 6)", avail_subjs, key="sp_subj")
        else:
            sp_subj = None
            st.caption("Preview Mode: replaying synthetic trials (run Colab notebook for real EEG).")
    with top_bar2:
        if st.button("Clear Message", use_container_width=True):
            st.session_state.typed_text = ""
            st.session_state.speller_hits = 0
            st.session_state.speller_total = 0
            st.session_state.last_event = None
            st.rerun()

    # Message box + live ITR
    sp_acc = (st.session_state.speller_hits / st.session_state.speller_total) if st.session_state.speller_total > 0 else 0.0
    sp_itr = compute_itr(40, sp_acc, cfg["data"]["window_sec"], cfg["data"]["gaze_shift_sec"])

    mb1, mb2, mb3 = st.columns([2.6, 0.7, 0.9])
    mb1.text_input("Decoded Output", value=st.session_state.typed_text, disabled=True)
    mb2.metric("Session Acc", f"{sp_acc*100:.0f}%" if st.session_state.speller_total else "—")
    mb3.metric("Live ITR", f"{sp_itr:.1f} bpm" if st.session_state.speller_total else "—")

    if st.session_state.last_event:
        ev = st.session_state.last_event
        st.caption(
            f"Last key gazed: **{ev['true_key']}** ({ev['true_freq']:.1f} Hz) → "
            f"Predicted: **{ev['pred_key']}** ({ev['pred_freq']:.1f} Hz, {ev['conf']:.1f}% confidence) — "
            f"{'MATCH' if ev['ok'] else 'MISS'}"
        )

    st.divider()
    # 5 x 8 keyboard grid
    for row in range(5):
        cols = st.columns(8)
        for col_idx in range(8):
            idx = row * 8 + col_idx
            key_lbl = speller_keys[idx]
            display_lbl = "SPACE" if key_lbl == " " else key_lbl
            btn_text = f"{display_lbl}\n{target_freqs[idx]:.1f}Hz"
            if cols[col_idx].button(btn_text, key=f"k_{idx}", use_container_width=True):
                if cache is not None and sp_subj is not None:
                    matches = np.where((cache["subjects"] == sp_subj) & (cache["y"] == idx))[0]
                    trial_x = cache["X"][matches[0]]
                else:
                    rng = np.random.default_rng()
                    raw_syn = generate_synthetic_ssvep_trial(
                        float(target_freqs[idx]), (idx % 4) * 0.5 * np.pi,
                        fs=fs, window_sec=cfg["data"]["window_sec"], snr_db=2.5, rng=rng,
                    )
                    sos = build_filter_bank(subbands, fs=fs)
                    trial_x = preprocess_trial(raw_syn, fs=fs, cue_offset_sec=0.0, visual_latency_sec=0.0,
                                               window_sec=cfg["data"]["window_sec"], sos_filters=sos)

                sp_model = model
                if sp_subj is not None:
                    sm = load_subject_model(cfg, sp_subj)
                    if sm is not None:
                        sp_model = sm
                with torch.no_grad():
                    xt = torch.tensor(trial_x, dtype=torch.float32, device=device).unsqueeze(0)
                    probs = torch.softmax(sp_model(xt), dim=-1).squeeze(0).cpu().numpy()
                pred_idx = int(np.argmax(probs))
                pred_key = speller_keys[pred_idx]

                if pred_key == "<-":
                    st.session_state.typed_text = st.session_state.typed_text[:-1]
                else:
                    st.session_state.typed_text += pred_key

                ok = pred_idx == idx
                st.session_state.speller_total += 1
                st.session_state.speller_hits += int(ok)
                st.session_state.last_event = {
                    "true_key": display_lbl,
                    "true_freq": float(target_freqs[idx]),
                    "pred_key": "SPACE" if pred_key == " " else pred_key,
                    "pred_freq": float(target_freqs[pred_idx]),
                    "conf": float(probs[pred_idx] * 100),
                    "ok": ok,
                }
                st.rerun()
