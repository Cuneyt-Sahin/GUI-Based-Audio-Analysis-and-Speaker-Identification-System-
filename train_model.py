# train_model.py
import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

import config as cfg
from feature_extraction import extract_features_from_file

def train():
    # Create model folder if missing
    if not os.path.exists(cfg.MODEL_PATH):
        os.makedirs(cfg.MODEL_PATH)

    X = []  # Features
    y = []  # Labels (names)

    print("🔄 Scanning dataset (flat structure)...")
    
    # Check files in data folder
    if not os.path.exists(cfg.DATA_PATH):
        print(f"❌ ERROR: '{cfg.DATA_PATH}' folder not found!")
        return

    files = os.listdir(cfg.DATA_PATH)
    wav_files = [f for f in files if f.lower().endswith('.wav')]

    if len(wav_files) == 0:
        print("❌ ERROR: No .wav files found in the 'data' folder!")
        return

    print(f"📄 Found {len(wav_files)} audio files.")

    for file_name in wav_files:
        file_path = os.path.join(cfg.DATA_PATH, file_name)
        
        person_name = os.path.splitext(file_name)[0]
        
        print(f"   👤 Processing {person_name}...")
        
        # Extract features
        chunks = extract_features_from_file(file_path)
        
        if chunks is not None and len(chunks) > 0:
            # Add each chunk to the dataset
            for chunk in chunks:
                X.append(chunk)
                y.append(person_name)
        else:
            print(f"      ⚠️ WARNING: Could not extract data from {file_name}.")
    
    # Stop if no data extracted
    if len(X) == 0:
        print("❌ ERROR: No data found. Check your audio files.")
        return

    # Convert lists to numpy arrays
    X = np.array(X)
    y = np.array(y)

    print(f"\n✅ Total training chunks: {len(X)}")
    print(f"✅ Classes: {np.unique(y)}")

    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Split data (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

    print("\n🚀 Training model (Random Forest)...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"\n🏆 Model Accuracy (Validation): %{acc*100:.2f}")
    print("-" * 30)
    
    # Print report when classes exist
    if len(np.unique(y)) > 0:
        print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Save
    joblib.dump(model, cfg.MODEL_FILE)
    joblib.dump(le, cfg.LABEL_FILE)
    print(f"💾 Model saved: {cfg.MODEL_FILE}")

if __name__ == "__main__":
    train()