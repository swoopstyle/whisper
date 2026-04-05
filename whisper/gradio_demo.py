import gradio as gr
import whisper

# Load the Whisper model (you can change 'base' to 'small', 'medium', etc.)
model = whisper.load_model('base')

def transcribe(audio, language):
    if audio is None:
        return "No audio provided."
    # Gradio provides audio as (sample_rate, numpy array)
    sample_rate, audio_data = audio
    # Save to a temporary file
    import tempfile
    import numpy as np
    import scipy.io.wavfile as wavfile
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wavfile.write(tmp.name, sample_rate, (audio_data * 32767).astype(np.int16))
        result = model.transcribe(tmp.name, language=language if language else None)
    return result["text"]

iface = gr.Interface(
    fn=transcribe,
    inputs=[
        gr.Audio(source="microphone", type="numpy", label="Speak here"),
        gr.Dropdown(["", "ro", "en"], label="Input Language (optional)", value="")
    ],
    outputs="text",
    title="Whisper Live Transcription",
    description="Record your voice and get instant transcription using OpenAI Whisper. Choose a language or leave blank for auto-detect."
)

if __name__ == "__main__":
    iface.launch()
