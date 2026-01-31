# predict.py
import joblib
import numpy as np
import os
import config as cfg
from feature_extraction import extract_features_from_file

def predict_audio(file_path):
    # 1. File and model checks
    if not os.path.exists(file_path):
        print(f"❌ ERROR: File not found: {file_path}")
        return

    try:
        model = joblib.load(cfg.MODEL_FILE)
        le = joblib.load(cfg.LABEL_FILE)
    except:
        print("❌ Model files are missing! Run 'train_model.py' first.")
        return

    print(f"\n🔍 Analyzing: {os.path.basename(file_path)}")
    
    # 2. Extract features
    features = extract_features_from_file(file_path)
    
    if features is None or len(features) == 0:
        print("⚠️ Could not extract features from the audio file.")
        return

    # 3. Decisive prediction (aggressive mode)
    try:
        # Get probabilities per chunk
        chunk_probs = model.predict_proba(features)
        
        # Average over chunks (most stable)
        avg_probs = np.mean(chunk_probs, axis=0)
        
        # Pick the top score directly (no threshold)
        winner_idx = np.argmax(avg_probs)
        winner_conf = avg_probs[winner_idx] * 100
        winner_name = le.inverse_transform([winner_idx])[0]

        # 4. Print result
        print("-" * 40)
        print(f"🗣️  IDENTITY: {winner_name.upper()}")
        print(f"📊 Confidence: %{winner_conf:.2f}")
        print("-" * 40)

        # (Optional) Show the runner-up
        sorted_indices = np.argsort(avg_probs)[::-1]
        runner_up_idx = sorted_indices[1]
        runner_up_name = le.inverse_transform([runner_up_idx])[0]
        runner_up_score = avg_probs[runner_up_idx] * 100
        
        print(f"ℹ️  Runner-up: {runner_up_name} (%{runner_up_score:.1f})")
        print("-" * 40)

    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        dosya = sys.argv[1]
    else:
        dosya = input("Drag the audio file to test: ")
    
    dosya = dosya.strip('"').strip("'").strip()
    predict_audio(dosya)