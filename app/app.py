# app/app.py

import os
import time
import datetime as dt

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import scipy.signal as signal

from brainflow import BoardShim, BrainFlowInputParams, BoardIds

# Make sure we can import from src/
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Optional: config loader (if you have config.yaml)
try:
    from src.utils import load_cfg
    CFG = load_cfg()
except Exception:
    CFG = {}


# -----------------------------
# Helpers
# -----------------------------
def init_session_state():
    if "mode" not in st.session_state:
        st.session_state.mode = "Demo (Simulated)"
    if "running" not in st.session_state:
        st.session_state.running = False
    if "demo_buffer" not in st.session_state:
        st.session_state.demo_buffer = np.array([])
    if "board" not in st.session_state:
        st.session_state.board = None
    if "fs" not in st.session_state:
        # default sampling rate
        st.session_state.fs = 250
    if "selected_channel" not in st.session_state:
        st.session_state.selected_channel = None


def bandpower(data, fs, band):
    """Compute band power using Welch."""
    fmin, fmax = band
    freqs, psd = signal.welch(data, fs=fs, nperseg=min(256, len(data)))
    idx = np.logical_and(freqs >= fmin, freqs <= fmax)
    return np.trapz(psd[idx], freqs[idx])


def compute_bandpowers(data, fs):
    bands = {
        "Delta (0.5–4 Hz)": (0.5, 4),
        "Theta (4–8 Hz)": (4, 8),
        "Alpha (8–12 Hz)": (8, 12),
        "Beta (12–30 Hz)": (12, 30),
    }
    powers = {name: bandpower(data, fs, rng) for name, rng in bands.items()}
    return powers


def apply_filters(eeg, fs, bp_low, bp_high, notch_freq, apply_bp=True, apply_notch=True):
    """Apply bandpass and notch filters."""
    x = eeg.copy()

    if apply_bp:
        sos = signal.butter(
            4,
            [bp_low, bp_high],
            btype="bandpass",
            fs=fs,
            output="sos",
        )
        x = signal.sosfilt(sos, x)

    if apply_notch and notch_freq > 0:
        # Notch filter around power-line frequency
        b, a = signal.iirnotch(notch_freq, 30, fs)
        x = signal.filtfilt(b, a, x)

    return x


def save_buffer_to_csv(buffer, fs, folder="data/recordings"):
    os.makedirs(folder, exist_ok=True)
    t = np.arange(len(buffer)) / fs
    df = pd.DataFrame({"time_s": t, "eeg": buffer})
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(folder, f"neurowell_eeg_{ts}.csv")
    df.to_csv(path, index=False)
    return path


# -----------------------------
# Streamlit UI
# -----------------------------
init_session_state()

st.set_page_config(page_title="NeuroWell EEG Dashboard", layout="wide")
st.title("🧠 NeuroWell – EEG Insight Dashboard")

st.markdown(
    """
A mini EEG lab for **student well-being & cognitive insight**.

- Switch between **simulated demo mode** and **live BrainFlow EEG**
- View **live waves**, **FFT spectrum**, and **bandpowers**
- Apply **filters** and select **channels** like real EEG software
"""
)

# Sidebar controls
st.sidebar.header("Settings")

mode = st.sidebar.radio(
    "Data source",
    ["Demo (Simulated)", "Live EEG (BrainFlow)"],
    index=0 if st.session_state.mode == "Demo (Simulated)" else 1,
)
st.session_state.mode = mode

fs = st.sidebar.number_input("Sampling rate (Hz)", 100, 1000, st.session_state.fs, 25)
st.session_state.fs = fs

window_secs = st.sidebar.slider("Time window (seconds)", 2, 15, 8)
buffer_len = window_secs * fs

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")

apply_bp = st.sidebar.checkbox("Bandpass filter", value=True)
bp_low, bp_high = st.sidebar.slider("Bandpass range (Hz)", 0, 100, (1, 40))
apply_notch = st.sidebar.checkbox("Notch filter", value=True)
notch_freq = st.sidebar.selectbox("Notch freq", [0, 50, 60], index=1)

st.sidebar.markdown("---")
st.sidebar.subheader("Controls")

start = st.sidebar.button("▶ Start")
stop = st.sidebar.button("⏹ Stop")

if start:
    st.session_state.running = True
if stop:
    st.session_state.running = False

st.sidebar.write(f"**Running:** {st.session_state.running}")

# Tabs for different visualizations
tab_time, tab_fft, tab_bands = st.tabs(["Waveform", "Spectrum (FFT)", "Bandpowers"])


# -----------------------------
# DEMO MODE
# -----------------------------
def update_demo_buffer():
    """Generate synthetic EEG-like data and append to buffer."""
    fs = st.session_state.fs
    duration = 0.25  # seconds per iteration
    n = int(fs * duration)

    # Frequencies for different bands
    alpha_f = st.sidebar.slider("Alpha freq (Hz)", 8, 12, 10)
    beta_f = st.sidebar.slider("Beta freq (Hz)", 13, 30, 18)
    theta_f = st.sidebar.slider("Theta freq (Hz)", 4, 8, 6)

    noise_level = st.sidebar.slider("Noise level", 0.0, 2.0, 0.5)

    t = np.arange(n) / fs
    alpha = 1.0 * np.sin(2 * np.pi * alpha_f * t)
    beta = 0.7 * np.sin(2 * np.pi * beta_f * t)
    theta = 0.5 * np.sin(2 * np.pi * theta_f * t)
    noise = noise_level * np.random.randn(n)

    chunk = alpha + beta + theta + noise

    buf = st.session_state.demo_buffer
    buf = np.concatenate([buf, chunk]) if buf.size else chunk
    if len(buf) > buffer_len:
        buf = buf[-buffer_len:]
    st.session_state.demo_buffer = buf
    return buf


# -----------------------------
# LIVE MODE (BRAINFLOW)
# -----------------------------
def get_board():
    if st.session_state.board is not None:
        return st.session_state.board

    port = st.sidebar.text_input("Serial port (e.g., COM3, /dev/ttyUSB0)", "COM3")
    board_name = st.sidebar.selectbox(
        "Board",
        [
            "Synthetic (for testing)",
            "Cyton",
            "Ganglion",
        ],
    )

    if board_name == "Synthetic (for testing)":
        board_id = BoardIds.SYNTHETIC_BOARD.value
    elif board_name == "Cyton":
        board_id = BoardIds.CYTON_BOARD.value
    else:
        board_id = BoardIds.GANGLION_BOARD.value

    params = BrainFlowInputParams()
    params.serial_port = port

    board = BoardShim(board_id, params)
    BoardShim.enable_dev_board_logger()
    board.prepare_session()
    board.start_stream()
    st.sidebar.success("✅ Board streaming started")
    st.session_state.board = board
    return board


def stop_board():
    if st.session_state.board is not None:
        try:
            st.session_state.board.stop_stream()
            st.session_state.board.release_session()
        except Exception:
            pass
        st.session_state.board = None


def get_live_buffer():
    fs = st.session_state.fs
    board = get_board()
    board_id = board.get_board_id()
    eeg_channels = board.get_eeg_channels(board_id)

    if st.session_state.selected_channel is None:
        st.session_state.selected_channel = eeg_channels[0]

    ch = st.sidebar.selectbox(
        "EEG channel index", eeg_channels, index=eeg_channels.index(st.session_state.selected_channel)
    )
    st.session_state.selected_channel = ch

    # Pull a short chunk each loop
    n = int(0.25 * fs)
    data = board.get_current_board_data(n)
    if data.shape[1] == 0:
        return np.array([])

    eeg = data[ch, :]

    buf = getattr(st.session_state, "live_buffer", np.array([]))
    buf = np.concatenate([buf, eeg]) if buf.size else eeg
    if len(buf) > buffer_len:
        buf = buf[-buffer_len:]
    st.session_state.live_buffer = buf
    return buf


# -----------------------------
# MAIN LOOP (single pass + rerun)
# -----------------------------
def main_pass():
    fs = st.session_state.fs
    mode = st.session_state.mode
    running = st.session_state.running

    if mode == "Demo (Simulated)":
        if not running:
            st.info("Press **Start** in the sidebar to begin simulated EEG.")
            buf = st.session_state.demo_buffer
        else:
            buf = update_demo_buffer()

    else:  # Live EEG
        if not running:
            st.info("Press **Start** in the sidebar to connect & stream from EEG board.")
            buf = getattr(st.session_state, "live_buffer", np.array([]))
        else:
            buf = get_live_buffer()

    if buf is None or len(buf) < int(0.5 * fs):
        with tab_time:
            st.warning("Waiting for enough data...")
        return

    # Apply filters
    filtered = apply_filters(
        buf,
        fs,
        bp_low=bp_low,
        bp_high=bp_high,
        notch_freq=notch_freq,
        apply_bp=apply_bp,
        apply_notch=apply_notch,
    )

    # -------- Waveform tab --------
    with tab_time:
        st.subheader("EEG Waveform (last {:.1f} s)".format(len(filtered) / fs))
        fig, ax = plt.subplots(figsize=(10, 3))
        t = np.arange(len(filtered)) / fs
        ax.plot(t, filtered)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude (µV)")
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("💾 Save current window to CSV"):
                path = save_buffer_to_csv(filtered, fs)
                st.success(f"Saved to `{path}`")
        with col2:
            st.caption(
                "Tip: use Demo mode if you don't have a device. "
                "Use Bandpass + Notch filters to clean the signal."
            )

    # -------- FFT tab --------
    with tab_fft:
        st.subheader("Power Spectrum (FFT / Welch)")
        freqs, psd = signal.welch(filtered, fs=fs, nperseg=min(512, len(filtered)))
        fig2, ax2 = plt.subplots(figsize=(10, 3))
        ax2.semilogy(freqs, psd)
        ax2.set_xlim(0, 60)
        ax2.set_xlabel("Frequency (Hz)")
        ax2.set_ylabel("PSD")
        ax2.grid(True, alpha=0.3)
        st.pyplot(fig2)

    # -------- Bandpower tab --------
    with tab_bands:
        st.subheader("Bandpowers (Delta / Theta / Alpha / Beta)")
        powers = compute_bandpowers(filtered, fs)
        labels = list(powers.keys())
        vals = list(powers.values())

        fig3, ax3 = plt.subplots(figsize=(6, 3))
        ax3.bar(labels, vals)
        ax3.set_ylabel("Power")
        ax3.tick_params(axis="x", rotation=20)
        st.pyplot(fig3)

        # Simple “insight” metrics
        alpha = powers["Alpha (8–12 Hz)"]
        beta = powers["Beta (12–30 Hz)"]
        theta = powers["Theta (4–8 Hz)"]

        focus_score = beta / (theta + 1e-6)
        calm_score = alpha / (beta + 1e-6)

        c1, c2 = st.columns(2)
        c1.metric("Focus score (β / θ)", f"{focus_score:0.2f}")
        c2.metric("Calmness score (α / β)", f"{calm_score:0.2f}")


# run one pass
main_pass()

# Rerun if streaming
if st.session_state.running:
    time.sleep(0.25)
    st.rerun()
else:
    if st.session_state.mode == "Live EEG (BrainFlow)":
        stop_board()
