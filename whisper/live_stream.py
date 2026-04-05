import argparse
import os
import tempfile

import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wavfile
import whisper
from pynput import keyboard


def find_default_input_device():
    devices = sd.query_devices()
    for i, info in enumerate(devices):
        if info["max_input_channels"] > 0:
            return i
    raise RuntimeError("No input device found")


def get_input_channels(device: int | None):
    if device is None:
        device = find_default_input_device()
    info = sd.query_devices(device)
    max_channels = info["max_input_channels"]
    if max_channels < 1:
        print(f"Device {device} has no input channels. Using default input device.")
        device = find_default_input_device()
        info = sd.query_devices(device)
        max_channels = info["max_input_channels"]
    return 1 if max_channels == 1 else min(2, max_channels), device


def record_to_wav(path: str, duration: float, sample_rate: int, device: int | None = None):
    channels, device = get_input_channels(device)
    if device is not None:
        sd.default.device = device

    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=channels,
        dtype="float32",
    )
    sd.wait()

    if channels > 1:
        audio = audio.mean(axis=1)

    audio = np.clip(audio.flatten(), -1.0, 1.0)
    wavfile.write(path, sample_rate, (audio * 32767).astype(np.int16))
    return audio


def main():
    parser = argparse.ArgumentParser(description="Live chunked speech transcription / translation")
    parser.add_argument("--model", default="tiny", help="Whisper model name")
    parser.add_argument("--chunk-seconds", type=float, default=5.0, help="Seconds per audio chunk")
    parser.add_argument("--translate", action="store_true", help="Translate speech to English")
    parser.add_argument("--language", default=None, help="Force language code, e.g. en, es, fr")
    parser.add_argument("--device", type=int, default=None, help="Input device index from sounddevice")
    args = parser.parse_args()

    sample_rate = 16000
    task = "translate" if args.translate else "transcribe"

    print(f"Loading model '{args.model}'...")
    model = whisper.load_model(args.model)
    print("Ready. Hold LEFT SHIFT to record/translate, press 'q' to quit.")

    from pynput.keyboard import Key
    recording = [False]
    temp_path = [None]
    audio_buffer = [None]

    def on_press(key):
        if key == Key.shift_l and not recording[0]:
            recording[0] = True
            print("\nRecording... (release LEFT SHIFT to stop)")
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                temp_path[0] = tmp.name
            channels, device_idx = get_input_channels(args.device)
            if device_idx is not None:
                sd.default.device = device_idx
            audio_buffer[0] = sd.rec(int(args.chunk_seconds * sample_rate), samplerate=sample_rate, channels=channels, dtype="float32")
        # No quit key; use Ctrl+C to exit

    def on_release(key):
        if key == Key.shift_l and recording[0]:
            sd.wait()  # Stop recording
            recording[0] = False
            audio = audio_buffer[0]
            if audio is not None:
                if audio.ndim > 1 and audio.shape[1] > 1:
                    audio = audio.mean(axis=1)
                audio = np.clip(audio.flatten(), -1.0, 1.0)
                wavfile.write(temp_path[0], sample_rate, (audio * 32767).astype(np.int16))
                print("Audio:", audio.shape, "min", audio.min(), "max", audio.max())
                # Run Whisper twice: once with Romanian, once with English
                print("\n--- Trying Romanian (ro) ---")
                result_ro = model.transcribe(temp_path[0], task=task, language="ro")
                lang_ro = result_ro.get("language", None)
                print(f"Detected language: {lang_ro}")
                print("Result (ro):")
                print(result_ro["text"].strip())

                print("\n--- Trying English (en) ---")
                result_en = model.transcribe(temp_path[0], task=task, language="en")
                lang_en = result_en.get("language", None)
                print(f"Detected language: {lang_en}")
                print("Result (en):")
                print(result_en["text"].strip())

                # Optionally, you could add logic to pick the best result based on confidence or text length

                if os.path.exists(temp_path[0]):
                    os.remove(temp_path[0])

    with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
        listener.join()


if __name__ == "__main__":
    main()