# app.py
import streamlit as st
import numpy as np
import librosa
import soundfile as sf
from io import BytesIO
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image
import base64

st.set_page_config(layout="centered")
st.title("Voice → Portrait (prototype)")

# -----------------------
# Load Stable Diffusion (adjust model to what you have)
# -----------------------
@st.cache_resource(show_spinner=False)
def load_pipeline():
    model_id = "runwayml/stable-diffusion-v1-5"  # example; change if needed
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        safety_checker=None, # consider leaving it on or handle appropriately
        revision="fp16" if torch.cuda.is_available() else None,
    )
    if torch.cuda.is_available():
        pipe = pipe.to("cuda")
    return pipe

pipe = load_pipeline()

# -----------------------
# Upload / record audio
# -----------------------
st.markdown("Upload a short voice clip (5-15s recommended).")
audio_file = st.file_uploader("WAV/MP3/OGG", type=["wav","mp3","ogg","m4a"])

if audio_file:
    # read bytes to numpy
    raw = audio_file.read()
    audio_bytes = BytesIO(raw)
    y, sr = librosa.load(audio_bytes, sr=22050, mono=True, duration=15.0)
    st.audio(raw)
    
    # -----------------------
    # Feature extraction
    # -----------------------
    # Basic features
    rms = librosa.feature.rms(y=y).mean()
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    spectral_flatness = librosa.feature.spectral_flatness(y=y).mean()
    # pitch estimation (pyin)
    try:
        f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
        # median pitch ignoring nans
        median_f0 = np.nanmedian(f0)
    except Exception:
        median_f0 = np.nan

    # normalize features into 0-1 ranges (simple)
    def norm(x, lo, hi):
        return float(np.clip((x - lo) / (hi - lo), 0, 1))
    f_pitch = norm(median_f0 if not np.isnan(median_f0) else 220, 80, 1000)
    f_energy = norm(rms, 0.001, 0.1)
    f_timbre = norm(spectral_flatness, 0, 0.5)
    f_brightness = norm(spectral_centroid, 1000, 6000)
    f_tempo = norm(tempo, 40, 220)

    st.write("Extracted features:")
    st.write({
        "median_f0 (Hz)": float(median_f0) if not np.isnan(median_f0) else None,
        "rms": float(rms),
        "tempo (BPM)": float(tempo),
        "spectral_centroid": float(spectral_centroid),
        "spectral_flatness": float(spectral_flatness)
    })

    # -----------------------
    # Map features to visual keywords
    # -----------------------
    # Color warmth
    warmth_score = f_brightness * 0.7 + f_pitch * 0.3
    palette = "warm golden hues" if warmth_score > 0.5 else "cool blue-green tones"

    # Abstraction
    abstraction_score = f_timbre
    style = "highly abstract, painterly brushstrokes" if abstraction_score > 0.5 else "realistic, smooth skin detail"

    # Energy -> contrast/sharpness
    energy_style = "high contrast, sharp features" if f_energy > 0.5 else "soft, low-contrast lighting"

    # Tempo -> motion / brushiness
    motion = "dynamic, gestural strokes" if f_tempo > 0.5 else "calm, soft blended strokes"

    # Build prompt
    prompt = (
        f"A portrait of a person, {palette}, {style}, {energy_style}, {motion}. "
        "Intricate facial features, cinematic lighting, artful composition, 4k detail."
    )

    st.write("Generated prompt:")
    st.write(prompt)

    # -----------------------
    # Generate image (Stable Diffusion)
    # -----------------------
    generate = st.button("Generate portrait")
    if generate:
        with st.spinner("Generating... (this requires GPU or will be slow on CPU)"):
            generator = torch.Generator(device="cuda") if torch.cuda.is_available() else torch.Generator()
            # optional seed from pitch to get reproducible mapping
            seed = int((f_pitch + f_energy + f_tempo) * 100000) % (2**31 - 1)
            gen = generator.manual_seed(seed) if torch.cuda.is_available() else None
            image = pipe(prompt, guidance_scale=7.5, num_inference_steps=30, generator=gen).images[0]
            st.image(image, caption="Portrait generated from your voice", use_column_width=True)
            # Save image for later
            buf = BytesIO()
            image.save(buf, format="PNG")
            st.download_button("Download PNG", buf.getvalue(), file_name="voice_portrait.png")