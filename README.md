# 🎙️ AI Speaker ID | Cyber Voice Recognition

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn)
![Librosa](https://img.shields.io/badge/Librosa-00C2FF?style=for-the-badge)

> **AI Speaker ID** is a modern **speaker recognition** app that identifies speakers from audio files. The project delivers an end‑to‑end solution using **MFCC features**, a **Random Forest** model, and a **cyberpunk‑styled** Streamlit interface.

---

> ### 🔴 [CLICK HERE FOR LIVE DEMO](https://gui-based-audio-analysis-and-speaker-identification-system-cs.streamlit.app)
> *Experience the real-time fraud detection simulation directly in your browser without installation.*

---

## 📸 Dashboard Preview

![Dashboard Preview 1](images/1.jpeg)
*Real-time speaker identification with cyberpunk-style cards.*
![Dashboard Preview 2](images/2.jpeg)
*Confidence gauge and spectrum visualization during playback.*
![Dashboard Preview 3](images/3.jpeg)
*Engineering details view with waveform and mel spectrogram.*


---

## ⚠️ Important Note (Data & Model)
- **Training data:** `.wav` files are expected in a **flat structure** under `data/`.
- **Test/simulation:** `.wav` files in `test_data/` are listed in the UI.
- **Model files:** `models/speaker_model.pkl` and `models/labels.pkl` are both required.

> File names are used directly as **labels**. Example: `ahmet.wav` → label = `ahmet`

---

## ✨ Highlights
- **🔊 Real‑Time Analysis:** Chunk‑level processing with live visualization.
- **📊 Confidence Scores:** Raw, smoothed, and Top‑2 margin metrics.
- **🧠 MFCC + RandomForest:** Classic yet robust feature set and fast classifier.
- **🎨 Cyber UI:** Neon/cyberpunk look with Plotly gauges.
- **📈 Test Score Card:** Computes **Accuracy / Precision / Recall / F1** from `test_data/`.

---

## 🧱 Project Structure
```bash
SpeakerID_Project/
├── app.py                 # Streamlit UI
├── train_model.py         # Model training
├── predict.py             # Single-file prediction
├── feature_extraction.py  # MFCC feature extraction
├── convert_audio.py       # Batch conversion (mp3/wav/m4a/flac → wav)
├── config.py              # Shared settings
├── models/                # speaker_model.pkl + labels.pkl
├── data/                  # Training data (.wav)
├── test_data/             # Test audio listed in the UI
├── assets/                # Profile images (optional)
└── requirements.txt       # Dependencies
```

---

## 🚀 Installation
```zsh
pip install -r requirements.txt
```

---

## ▶️ Run the App
```zsh
streamlit run app.py
```

---

## 🎯 Training
You can use gelen dosyalar/ folder to convert from mp3,m4a,flac etc to wav with convert_audio python file.
Place `.wav` files in `data/` using the **speaker name as file name**, then:
```zsh
python train_model.py
```

> After training, the **model** and **label encoder** are saved to `models/`.

---

## 🔍 Prediction (CLI)
```zsh
python predict.py /path/to/your.wav
```

---

## 🔁 Batch Conversion
Drop audio files into `gelen_dosyalar/`:
```zsh
python convert_audio.py
```

---

## 📊 Model Score (UI)
The **Model Score** card in the sidebar uses files in `test_data/` to compute:
- **Accuracy**
- **Precision**
- **Recall**
- **F1 (Macro)**

These metrics are calculated automatically.

---

## 🖼️ Screenshot (Optional)
> You can add a screenshot to `assets/` and showcase it here.

---

## 🤝 Contributing
PRs and suggestions are welcome. We can plan new features together.

---

## 👨‍💻 Author
Cüneyt Şahin

[LinkedIn Profile](https://www.linkedin.com/in/cuneyt-sahin)

[GitHub Profile](https://github.com/Cuneyt-Sahin)
