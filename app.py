import os
import whisper
import speech_recognition as sr
import librosa
import numpy as np
import spacy
import streamlit as st
import pandas as pd
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from joblib import dump, load
import pyaudio

# -----------------------------
# Setup
# -----------------------------
st.set_page_config(page_title="Brain & Parkinson's Check", layout="wide")
nlp = spacy.load("en_core_web_sm")

# -----------------------------
# Folders & Files
# -----------------------------
RECORDINGS_DIR = "recordings"
MODELS_DIR = "models"
SPEECH_FEATURES_FILE = "speech_metrics.csv"
PARKINSONS_DATASET_FILE = "parkinsons_dataset.csv"
PD_MODEL_FILE = os.path.join(MODELS_DIR, "pd_model.joblib")

os.makedirs(RECORDINGS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# -----------------------------
# Utility: Microphone detection
# -----------------------------
def get_microphone_index():
    p = pyaudio.PyAudio()
    device_index = None
    for i in range(p.get_device_count()):
        info = p.get_device_info_by_index(i)
        if info.get("maxInputChannels") > 0 and device_index is None:
            device_index = i
    p.terminate()
    return device_index

# -----------------------------
# Feature Extraction
# -----------------------------
def extract_audio_features(file_path):
    y, sr_rate = librosa.load(file_path, sr=None)
    duration = librosa.get_duration(y=y, sr=sr_rate)
    energy = float(np.mean(librosa.feature.rms(y=y)))
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr_rate)
    pitch_values = librosa.yin(y, fmin=50, fmax=300, sr=sr_rate)
    pitch_values = pitch_values[~np.isnan(pitch_values)]
    pitch_std = float(np.std(pitch_values)) if len(pitch_values) > 0 else 0
    return {"duration": duration, "energy": energy, "tempo": float(np.mean(tempo)), "pitch_std": pitch_std}

def extract_text_features(text):
    doc = nlp(text)
    words = len([token for token in doc if token.is_alpha])
    pauses = text.count(",") + text.count(";") + text.count("...") + text.count("--")
    return {"words": words, "pauses": pauses}

# -----------------------------
# Brain Health Assessment
# -----------------------------
def brain_health_status(features, reference_df):
    numeric_cols = ["words","duration","energy","tempo","pitch_std","pauses","speech_rate_wpm"]

    for col in numeric_cols:
        if col not in reference_df.columns:
            reference_df[col] = 0

    reference_df = reference_df.dropna(subset=["words","duration"])
    if reference_df.empty:
        return "No reference data 🟠"

    reference_df_numeric = reference_df[numeric_cols]
    ref_mean = reference_df_numeric.mean()
    ref_std = reference_df_numeric.std()

    score = 0
    user_wpm = features["speech_rate_wpm"]

    if abs(user_wpm - ref_mean["speech_rate_wpm"]) <= ref_std["speech_rate_wpm"]:
        score += 1
    if abs(features["pitch_std"] - ref_mean["pitch_std"]) <= ref_std["pitch_std"]:
        score += 1
    if abs(features["energy"] - ref_mean["energy"]) <= ref_std["energy"]:
        score += 1
    if abs(features["pauses"] - ref_mean["pauses"]) <= ref_std["pauses"]:
        score += 1

    if score >= 3:
        return "Healthy 🟢"
    elif score == 2:
        return "Slightly Off 🟡"
    else:
        return "Needs Attention 🔴"

# -----------------------------
# Parkinson's Model Training
# -----------------------------
def train_parkinsons_model():
    if not os.path.exists(PARKINSONS_DATASET_FILE):
        st.warning("Parkinson's dataset not found! Place 'parkinsons_dataset.csv' in the folder.")
        return None

    df = pd.read_csv(PARKINSONS_DATASET_FILE)
    feature_cols = ["tempo", "pitch_std", "energy", "speech_rate_wpm", "pauses"]
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0

    if "status" not in df.columns:
        st.error("Dataset must contain 'status' column: 0=healthy, 1=PD")
        return None

    X = df[feature_cols]
    y = df["status"]

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    dump(model, PD_MODEL_FILE)
    st.success("Parkinson's model trained and saved!")
    return model

# -----------------------------
# Parkinson's Prediction
# -----------------------------
def predict_parkinsons(features):
    if not os.path.exists(PD_MODEL_FILE):
        model = train_parkinsons_model()
        if model is None:
            return "Parkinson's model not found 🟠"
    else:
        model = load(PD_MODEL_FILE)

    X = np.array([[features["tempo"], features["pitch_std"], features["energy"], features["speech_rate_wpm"], features["pauses"]]])
    pred = model.predict(X)
    return "High Risk 🔴" if pred[0]==1 else "Low Risk 🟢"

# -----------------------------
# Main Speech Analysis
# -----------------------------
def analyze_speech(audio_file):
    model_whisper = whisper.load_model("small")

    text = model_whisper.transcribe(audio_file)['text']
    st.write("Transcription:", text)

    audio_feats = extract_audio_features(audio_file)
    text_feats = extract_text_features(text)
    speech_rate = text_feats["words"] / (audio_feats["duration"]/60) if audio_feats["duration"]>0 else 0
    features = {**audio_feats, **text_feats, "speech_rate_wpm": speech_rate}

    df_row = pd.DataFrame([features])
    if os.path.exists(SPEECH_FEATURES_FILE):
        df_row.to_csv(SPEECH_FEATURES_FILE, mode="a", header=False, index=False)
    else:
        df_row.to_csv(SPEECH_FEATURES_FILE, index=False)

    ref_df = pd.read_csv(SPEECH_FEATURES_FILE) if os.path.exists(SPEECH_FEATURES_FILE) else pd.DataFrame()
    brain_status = brain_health_status(features, ref_df)
    pd_risk = predict_parkinsons(features)

    st.subheader("🧠 Brain Health Status")
    st.metric("Status", brain_status)
    st.write(f"Speech Rate (WPM): {round(speech_rate,2)}")
    st.write(f"Pitch Variation: {round(audio_feats['pitch_std'],2)}")
    st.write(f"Energy: {round(audio_feats['energy'],5)}")
    st.write(f"Pauses: {text_feats['pauses']}")
    st.write(f"Words Spoken: {text_feats['words']}")

    st.subheader("🧬 Parkinson's Risk")
    st.metric("Risk Level", pd_risk)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🧠 Brain Health & Parkinson's Voice Check")

col1, col2 = st.columns(2)

with col1:
    if st.button("🎤 Record with Microphone"):
        mic_index = get_microphone_index()
        if mic_index is None:
            st.error("🚨 No microphone detected. Please upload a file instead.")
        else:
            recognizer = sr.Recognizer()
            with sr.Microphone(device_index=mic_index) as source:
                st.info("🎤 Speak now...")
                audio = recognizer.listen(source, timeout=None, phrase_time_limit=30)

                st.success("✅ Recording complete!")

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            audio_file = os.path.join(RECORDINGS_DIR, f"speech_{timestamp}.wav")
            with open(audio_file, "wb") as f:
                f.write(audio.get_wav_data())
            
            analyze_speech(audio_file)

with col2:
    uploaded_file = st.file_uploader("📂 Or upload a speech audio file", type=["wav","mp3"])
    if uploaded_file:
        file_path = os.path.join(RECORDINGS_DIR, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.read())
        st.success("✅ File uploaded!")
        analyze_speech(file_path)