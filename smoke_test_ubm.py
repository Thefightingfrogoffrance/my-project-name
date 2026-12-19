import numpy as np
import torch
from adapter import MuseToUbmAdapter, MuseConfig
from universal_brain import load_encoder, load_processor

MODEL = "xtiny"
WINDOW = 40.0                                    # 40 s recording

cfg = MuseConfig(window_seconds=WINDOW)
adapter = MuseToUbmAdapter(cfg)

# 40 s × 256 Hz = 10240 samples
t = np.arange(int(256 * WINDOW)) / 256.0
sine4 = np.repeat(np.sin(2 * np.pi * 10 * t)[:, None], 4, axis=1)
adapter.ingest_chunk(sine4)

raw = adapter.process_window()
print("adapter output:", raw.get_data().shape, raw.info["sfreq"])

processor = load_processor(MODEL, device="eeg")
encoder = load_encoder(MODEL, device="eeg")

# five 8-second windows from the 40 s recording
starts = [0.0, 8.0, 16.0, 24.0, 32.0]
inputs = processor(raw, starts=starts, duration=8.0)
print("x:", tuple(inputs["x"].shape))
print("channel_positions:", tuple(inputs["channel_positions"].shape))

with torch.no_grad():
    tokens = encoder(**inputs)
print("tokens:", tuple(tokens.shape))
emb = tokens.mean(dim=1)
print("embedding:", tuple(emb.shape))