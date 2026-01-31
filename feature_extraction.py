# feature_extraction.py
import librosa
import numpy as np
import config as cfg

def extract_features_from_file(file_path):
    """
    Takes an audio file, slices it according to config settings,
    and extracts features for each slice.
    Returns: (X_data, file_success)
    """
    features_list = []
    
    try:
        # 1. Load audio
        # kaiser_fast: faster loading
        audio, sr = librosa.load(file_path, sr=cfg.SAMPLE_RATE, res_type='kaiser_fast')
        
        # 2. Trim silence
        # top_db=20: trims sounds below 20dB (breath, gaps)
        audio, _ = librosa.effects.trim(audio, top_db=20)
        
        # 3. Slice into windows (sliding window)
        # Total length in samples
        total_samples = len(audio)
        # Window length in samples
        window_samples = int(cfg.DURATION * cfg.SAMPLE_RATE)
        # Hop length in samples
        hop_samples = int(cfg.HOP_LENGTH * cfg.SAMPLE_RATE)
        
        # Loop over sliding windows
        for start in range(0, total_samples - window_samples, hop_samples):
            end = start + window_samples
            chunk = audio[start:end]
            
            # 4. Extract MFCC
            # Compute features for the chunk
            mfcc = librosa.feature.mfcc(y=chunk, sr=sr, n_mfcc=cfg.N_MFCC)
            
            # Average across time to a single vector
            # (40, time) -> (40,)
            mfcc_scaled = np.mean(mfcc.T, axis=0)
            
            features_list.append(mfcc_scaled)
            
        return np.array(features_list)

    except Exception as e:
        print(f"ERROR: Issue while processing {file_path} -> {e}")
        return None