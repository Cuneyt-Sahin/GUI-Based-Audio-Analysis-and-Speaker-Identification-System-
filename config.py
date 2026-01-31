# config.py
import os

# --- ADVANCED AUDIO SETTINGS ---

# 16000 Hz is the industry standard for human speech.
SAMPLE_RATE = 16000      


DURATION = 2.0           


HOP_LENGTH = 0.5         

N_MFCC = 40              

# --- FOLDER PATHS ---
DATA_PATH = "data"
MODEL_PATH = "models"
MODEL_FILE = os.path.join(MODEL_PATH, "speaker_model.pkl")
LABEL_FILE = os.path.join(MODEL_PATH, "labels.pkl")