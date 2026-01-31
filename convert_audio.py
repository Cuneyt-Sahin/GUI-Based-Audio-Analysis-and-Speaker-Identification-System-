import os
import librosa
import soundfile as sf
import numpy as np

# --- SETTINGS ---
GELEN_KLASOR = "gelen_dosyalar"  
CIKIS_KLASORU = "data"           
HEDEF_SR = 16000                 

def toplu_donustur():
    if not os.path.exists(GELEN_KLASOR):
        os.makedirs(GELEN_KLASOR)
        print(f"📁 '{GELEN_KLASOR}' folder created.")
        return

    if not os.path.exists(CIKIS_KLASORU):
        os.makedirs(CIKIS_KLASORU)

    # List files
    dosyalar = [f for f in os.listdir(GELEN_KLASOR) if f.endswith(('.mp3', '.wav', '.m4a', '.flac'))]
    
    if not dosyalar:
        print("❌ No files found! Please add files to the 'gelen_dosyalar' folder.")
        return

    print(f"🔄 Converting {len(dosyalar)} files...\n")

    for dosya_adi in dosyalar:
        try:
            giris_yolu = os.path.join(GELEN_KLASOR, dosya_adi)
            
            # Normalize file name (spaces to underscore, remove extension)
            saf_isim = os.path.splitext(dosya_adi)[0].replace(" ", "_").lower()
            cikis_yolu = os.path.join(CIKIS_KLASORU, f"{saf_isim}.wav")
            
            print(f"⚙️ Processing: {dosya_adi} -> 16kHz Mono WAV")
            
            # 1. Load (Librosa enforces mono and target SR)
            y, sr = librosa.load(giris_yolu, sr=HEDEF_SR, mono=True)
            
            # 2. Save (clean WAV)
            sf.write(cikis_yolu, y, HEDEF_SR)
            
            print(f"✅ Ready: {cikis_yolu}")
            
        except Exception as e:
            print(f"⚠️ ERROR: {dosya_adi} could not be converted. Reason: {e}")

if __name__ == "__main__":
    toplu_donustur()