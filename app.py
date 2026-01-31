import streamlit as st
import os
import joblib
import numpy as np
import librosa
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import plotly.graph_objects as go
import time
import config as cfg
from PIL import Image, ImageOps
import collections
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from feature_extraction import extract_features_from_file

# --- PAGE SETTINGS ---
st.set_page_config(page_title="AI Speaker ID", page_icon="🎙️", layout="wide")

# --- CSS STYLES (NEON BLUE/CYBERPUNK) ---
st.markdown("""
    <style>
        .stApp {
            background: radial-gradient(ellipse at bottom, #1b2735 0%, #090a0f 100%);
            font-family: 'Inter', sans-serif;
        }
        div[data-testid="stVerticalBlock"] > div[style*="border"] {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            border-radius: 20px !important;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
            padding: 20px !important;
        }
        h1, h2, h3, h4, h5 { color: #ffffff !important; }
        p, label, .stMarkdown { color: #b0b8c4 !important; }
        h1 {
            text-align: center;
            background: linear-gradient(90deg, #00d2ff, #3a7bd5);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        div.stButton > button {
            width: 100%; height: 3.5em; border-radius: 12px !important; border: none !important;
            font-weight: 700 !important; color: white !important; transition: all 0.4s ease;
        }
        div.stButton > button:not([kind="primary"]) {
            background: linear-gradient(135deg, #00d2ff 0%, #3a7bd5 100%);
        }
        div.stButton > button:not([kind="primary"]):hover {
            transform: scale(1.03); box-shadow: 0 0 20px rgba(0, 210, 255, 0.7);
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
        }
        .stTabs [data-baseweb="tab-list"] {
            background-color: rgba(255,255,255,0.05); border-radius: 15px; padding: 8px;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(90deg, #00d2ff, #3a7bd5) !important; color: white !important;
        }
        section[data-testid="stSidebar"] { background-color: #0f1724; border-right: 1px solid rgba(255,255,255,0.1); }
        section[data-testid="stSidebar"] .stMarkdown { color: #b7c1d4 !important; }
        .stAlert { background: rgba(255, 255, 255, 0.05) !important; color: white !important; border-radius: 15px !important; }
        .sidebar-card {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 14px 16px;
            margin-bottom: 12px;
            box-shadow: 0 6px 18px rgba(0,0,0,0.25);
        }
        .sidebar-title {
            font-weight: 700;
            letter-spacing: 0.5px;
            color: #e6f1ff;
            margin-bottom: 6px;
        }
        .sidebar-kpi {
            font-size: 20px;
            font-weight: 800;
            color: #00d4ff;
        }
        .sidebar-sub {
            font-size: 12px;
            color: #8da2c0;
        }
    </style>
""", unsafe_allow_html=True)

# --- SESSION STATE (Microphone states removed) ---
if 'active_file' not in st.session_state: st.session_state.active_file = None
if 'is_playing' not in st.session_state: st.session_state.is_playing = False
if 'smooth_score' not in st.session_state: st.session_state.smooth_score = 0.0
if 'raw_conf' not in st.session_state: st.session_state.raw_conf = 0.0
if 'gap_conf' not in st.session_state: st.session_state.gap_conf = 0.0

# --- MODEL LOADING ---
@st.cache_resource
def load_models():
    try:
        model = joblib.load(cfg.MODEL_FILE)
        le = joblib.load(cfg.LABEL_FILE)
        return model, le
    except: return None, None

model, le = load_models()

# --- HELPER FUNCTIONS ---
def format_name(raw_name):
    name = raw_name.lower().replace(".wav", "")
    name = ''.join([i for i in name if not i.isdigit()])
    name = name.replace("_", " ").strip()
    return name.upper()

@st.cache_data
def load_and_crop_image(path):
    if not path or not os.path.exists(path): return None
    try:
        img = Image.open(path)
        img = ImageOps.fit(img, (300, 300), Image.LANCZOS) 
        return img
    except: return None

def get_profile_image(name):
    search_term = name.lower().replace(".wav", "").replace("_", "").replace(" ", "")
    search_term = ''.join([i for i in search_term if not i.isdigit()])
    assets_dir = "assets"
    if not os.path.exists(assets_dir): return "https://cdn.pixabay.com/photo/2015/10/05/22/37/blank-profile-picture-973460_960_720.png"
    for f in os.listdir(assets_dir):
        if not f.endswith(('.jpg', '.jpeg', '.png')): continue
        file_clean = f.lower().replace(".jpg", "").replace(".jpeg", "").replace(".png", "").replace("_", "")
        if search_term in file_clean or file_clean in search_term: return os.path.join(assets_dir, f)
    default_path = os.path.join(assets_dir, "default.jpg")
    return default_path if os.path.exists(default_path) else "https://cdn.pixabay.com/photo/2015/10/05/22/37/blank-profile-picture-973460_960_720.png"

def get_retro_plot(chunk, sr):
    if chunk is None or len(chunk) == 0 or np.max(np.abs(chunk)) < 0.001:
        band_values = [2] * 12
    else:
        n_fft = 512 
        D = np.abs(librosa.stft(chunk, n_fft=n_fft))
        magnitude_db = librosa.amplitude_to_db(np.mean(D, axis=1), ref=np.max)
        target_freqs = [60, 150, 300, 600, 1000, 2000, 3500, 5000, 8000, 10000, 13000, 16000]
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        band_values = []
        for tf in target_freqs:
            idx = np.argmin(np.abs(freqs - tf))
            val = magnitude_db[idx] if idx < len(magnitude_db) else -80
            norm = (val + 80) * 1.5
            band_values.append(max(5, min(100, norm)))

    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_alpha(0)
    ax.set_facecolor((0,0,0,0))
    bars = ax.bar(range(len(band_values)), band_values, color='#00d4ff', width=0.7)
    cmap = mcolors.LinearSegmentedColormap.from_list("", ["#00c6ff", "#0072ff", "#7a00ff"]) 
    for bar, h in zip(bars, band_values):
        bar.set_color(cmap(h/110)); bar.set_alpha(0.9)
    ax.set_ylim(0, 105); ax.axis('off')
    plt.close(fig)
    return fig

def analyze_chunk_raw_probs(chunk, sr):
    if model is None: return None
    try:
        mfcc = librosa.feature.mfcc(y=chunk, sr=sr, n_mfcc=cfg.N_MFCC)
        mfcc_scaled = np.mean(mfcc.T, axis=0).reshape(1, -1)
        probs = model.predict_proba(mfcc_scaled)[0]
        return probs
    except: return None

@st.cache_data
def evaluate_model_on_test_data(model_path, label_path, test_folder):
    if not os.path.exists(test_folder):
        return None

    try:
        eval_model = joblib.load(model_path)
        eval_le = joblib.load(label_path)
    except:
        return None

    wav_files = [f for f in os.listdir(test_folder) if f.lower().endswith('.wav')]
    if len(wav_files) == 0:
        return None

    y_true = []
    y_pred = []

    for file_name in wav_files:
        file_path = os.path.join(test_folder, file_name)
        true_label = os.path.splitext(file_name)[0]

        features = extract_features_from_file(file_path)
        if features is None or len(features) == 0:
            continue

        try:
            probs = eval_model.predict_proba(features)
            avg_probs = np.mean(probs, axis=0)
            pred_idx = np.argmax(avg_probs)
            pred_label = eval_le.inverse_transform([pred_idx])[0]
        except:
            continue

        y_true.append(true_label)
        y_pred.append(pred_label)

    if len(y_true) == 0:
        return None

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    accuracy = accuracy_score(y_true, y_pred)

    return {
        "count": len(y_true),
        "accuracy": accuracy * 100,
        "precision": precision * 100,
        "recall": recall * 100,
        "f1": f1 * 100,
    }

# ================= UI LAYOUT =================

with st.sidebar:
    st.markdown("<h2 style='text-align: center; color: #00d4ff;'>🎛️ CONTROL PANEL</h2>", unsafe_allow_html=True)
    if model is None: st.error("🚨 Check model files!"); st.stop()

    st.markdown("""
        <div class='sidebar-card'>
            <div class='sidebar-title'>Status</div>
            <div class='sidebar-kpi'>✅ Ready</div>
            <div class='sidebar-sub'>File analysis mode active</div>
        </div>
    """, unsafe_allow_html=True)

    active_name = os.path.basename(st.session_state.active_file) if st.session_state.active_file else "—"
    st.markdown(f"""
        <div class='sidebar-card'>
            <div class='sidebar-title'>Active File</div>
            <div class='sidebar-kpi'>{format_name(active_name) if active_name != '—' else '—'}</div>
            <div class='sidebar-sub'>Select from the test_data folder</div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
        <div class='sidebar-card'>
            <div class='sidebar-title'>Confidence Details</div>
            <div class='sidebar-sub'>Raw: %{st.session_state.raw_conf:.1f}</div>
            <div class='sidebar-sub'>Smoothed: %{st.session_state.smooth_score:.1f}</div>
            <div class='sidebar-sub'>Top-2 Margin: %{st.session_state.gap_conf:.1f}</div>
        </div>
    """, unsafe_allow_html=True)

    score = evaluate_model_on_test_data(cfg.MODEL_FILE, cfg.LABEL_FILE, "test_data")
    if score:
        st.markdown(f"""
            <div class='sidebar-card'>
                <div class='sidebar-title'>Model Score (Test Data)</div>
                <div class='sidebar-sub'>Samples: {score['count']}</div>
                <div class='sidebar-sub'>Accuracy: %{score['accuracy']:.1f}</div>
                <div class='sidebar-sub'>Precision: %{score['precision']:.1f}</div>
                <div class='sidebar-sub'>Recall: %{score['recall']:.1f}</div>
                <div class='sidebar-sub'>F1 (Macro): %{score['f1']:.1f}</div>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
            <div class='sidebar-card'>
                <div class='sidebar-title'>Model Score (Test Data)</div>
                <div class='sidebar-sub'>Not enough data for evaluation.</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    if st.button("🔄 Reset System"):
        st.session_state.active_file = None; st.session_state.is_playing = False
        st.session_state.smooth_score = 0.0; st.rerun()

st.markdown("<h1>🎙️ AI SPEAKER RECOGNITION</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; letter-spacing: 2px; margin-bottom: 40px; color: #00d4ff !important;'>REAL-TIME VOICE SIGNATURE ANALYSIS SYSTEM</p>", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["⚡ FILE ANALYSIS", "🔬 ENGINEERING DETAILS"])

with tab1:
    col1, col2, col3 = st.columns([1, 1, 1.5])
    with col1:
        with st.container(border=True):
            st.markdown("<h4 style='text-align: center; color: #00d4ff;'>👤 PREDICTED</h4>", unsafe_allow_html=True)
            photo_spot = st.empty(); name_spot = st.empty()
            img = load_and_crop_image(get_profile_image("default"))
            photo_spot.image(img, use_container_width=True)
            name_spot.markdown("<h3 style='text-align: center; color: #888;'>Select a file</h3>", unsafe_allow_html=True)

    with col2:
        with st.container(border=True):
            st.markdown("<h4 style='text-align: center; color: #00d4ff;'>🎯 CONFIDENCE SCORE</h4>", unsafe_allow_html=True)
            gauge_spot = st.empty()
            fig_init = go.Figure(go.Indicator(
                mode="gauge+number", value=0,
                gauge={'axis': {'range': [0, 100]}, 'bar': {'color': "#333"}, 'bgcolor': "rgba(0,0,0,0)", 'bordercolor': "rgba(255,255,255,0.1)"}
            ))
            fig_init.update_layout(height=250, margin=dict(t=20,b=20,l=30,r=30), paper_bgcolor="rgba(0,0,0,0)", font={'color': "white"})
            gauge_spot.plotly_chart(fig_init, use_container_width=True)

    with col3:
        with st.container(border=True):
            st.markdown("<h4 style='text-align: center; color: #00d4ff;'>🎛️ FREKANS SPEKTRUMU</h4>", unsafe_allow_html=True)
            retro_spot = st.empty()
            retro_spot.pyplot(get_retro_plot(None, cfg.SAMPLE_RATE))

    # Stop button shown only while playing
    if st.session_state.is_playing:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("⏹ STOP ANALYSIS", type="primary"):
            st.session_state.is_playing = False; st.rerun()

with tab2:
    if st.session_state.active_file:
        file_path = st.session_state.active_file
        y_full, sr = librosa.load(file_path, sr=cfg.SAMPLE_RATE)
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown("#### Waveform")
                fig_wave, ax_wave = plt.subplots(figsize=(10, 4)); fig_wave.patch.set_alpha(0); ax_wave.set_facecolor((0,0,0,0))
                librosa.display.waveshow(y_full, sr=sr, ax=ax_wave, color="#00d4ff"); ax_wave.axis('off'); st.pyplot(fig_wave)
        with c2:
            with st.container(border=True):
                st.markdown("#### Mel Spectrogram")
                fig_spec, ax_spec = plt.subplots(figsize=(10, 4)); fig_spec.patch.set_alpha(0); ax_spec.set_facecolor((0,0,0,0))
                D = librosa.amplitude_to_db(np.abs(librosa.stft(y_full)), ref=np.max)
                librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log', ax=ax_spec, cmap='inferno'); ax_spec.axis('off'); st.pyplot(fig_spec)
    else: st.info("Play a file to view technical details.")

# --- AUDIO LIBRARY (Now open by default) ---
st.markdown("### 📂 Audio Library")
test_folder = "test_data"
if os.path.exists(test_folder):
    files = [f for f in os.listdir(test_folder) if f.endswith('.wav')]
    cols = st.columns(4)
    for idx, file_name in enumerate(files):
        with cols[idx % 4]:
            with st.container(border=True):
                st.markdown(f"<h5 style='text-align:center; margin:0; color:#eee; font-weight:600;'>{format_name(file_name)}</h5>", unsafe_allow_html=True)
                img_path = get_profile_image(file_name)
                st.image(load_and_crop_image(img_path), width="stretch")
                if st.button(f"▶ PLAY", key=f"btn_{file_name}", use_container_width=True):
                    st.session_state.active_file = os.path.join(test_folder, file_name)
                    st.session_state.is_playing = True; st.rerun()

# --- CONFIDENCE BOOSTING ALGORITHM ---
def calculate_boosted_score(new_val, current_val):
    if new_val > 50:
        boosted_val = new_val + ((100 - new_val) * 0.6) 
    else:
        boosted_val = new_val 

    if boosted_val > current_val:
        return (current_val * 0.2) + (boosted_val * 0.8) 
    else:
        return (current_val * 0.95) + (boosted_val * 0.05) 

# --- SYNCHRONOUS PLAYBACK (Microphone section removed) ---
if st.session_state.is_playing and st.session_state.active_file:
    file_path = st.session_state.active_file
    y_full, sr = librosa.load(file_path, sr=cfg.SAMPLE_RATE)
    st.audio(file_path, autoplay=True)
    time.sleep(1.0)
    
    chunk_duration = 0.5
    chunk_samples = int(chunk_duration * sr)
    total_chunks = len(y_full) // chunk_samples
    prog_bar = tab1.progress(0)
    
    probs_history = collections.deque(maxlen=3)
    
    last_name, last_time, PERSISTENCE = None, 0, 2.0

    for i in range(total_chunks):
        loop_start = time.time()
        if not st.session_state.is_playing: break
        start = i * chunk_samples
        chunk = y_full[start:i*chunk_samples+chunk_samples]
        
        raw_probs = analyze_chunk_raw_probs(chunk, sr)
        
        name = "Belirsiz"
        current_raw_conf = 0
        
        if raw_probs is not None:
            probs_history.append(raw_probs)
            avg_probs = np.mean(probs_history, axis=0)
            pred_idx = np.argmax(avg_probs)
            name = le.classes_[pred_idx]
            current_raw_conf = avg_probs[pred_idx] * 100
            sorted_probs = np.sort(avg_probs)[::-1]
            gap_conf = (sorted_probs[0] - sorted_probs[1]) * 100 if len(sorted_probs) > 1 else current_raw_conf
            st.session_state.raw_conf = current_raw_conf
            st.session_state.gap_conf = gap_conf
        
        # SKOR HESAPLA
        st.session_state.smooth_score = calculate_boosted_score(current_raw_conf, st.session_state.smooth_score)
        display_conf = st.session_state.smooth_score
        
        if display_conf > 50:
            last_name, last_time = name, time.time()
            name_spot.markdown(f"<h3 style='text-align: center; color: #00FF7F; text-shadow: 0 0 20px #00FF7F;'>{format_name(name)}</h3>", unsafe_allow_html=True)
            photo_spot.image(load_and_crop_image(get_profile_image(name)), width="stretch")
        elif last_name and (time.time() - last_time < PERSISTENCE):
            name_spot.markdown(f"<h3 style='text-align: center; color: #00FF7F; opacity: 0.7;'>{format_name(last_name)}</h3>", unsafe_allow_html=True)
            photo_spot.image(load_and_crop_image(get_profile_image(last_name)), width="stretch")
        else:
            name_spot.markdown(f"<h3 style='text-align: center; color: #FFD700;'>Analyzing...</h3>", unsafe_allow_html=True)
            photo_spot.image(load_and_crop_image(get_profile_image("default")), width="stretch")
        
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=display_conf,
            gauge={'axis': {'range': [0, 100]}, 'bar': {'color': "#00FF7F" if display_conf>75 else "#FF4500"}, 'bgcolor': "rgba(0,0,0,0)"}
        ))
        fig_gauge.update_layout(height=250, margin=dict(t=20,b=20,l=30,r=30), paper_bgcolor="rgba(0,0,0,0)", font={'color': "white"})
        gauge_spot.plotly_chart(fig_gauge, width="stretch", key=f"g_{i}")
        
        retro_spot.pyplot(get_retro_plot(chunk, sr))
        prog_bar.progress((i+1)/total_chunks)
        
        process_time = time.time() - loop_start
        sleep_time = max(0, chunk_duration - process_time)
        time.sleep(sleep_time)
        
    st.session_state.is_playing = False; st.success("✅ Completed")