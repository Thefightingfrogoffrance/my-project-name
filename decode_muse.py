import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from adapter import MuseConfig, MuseToUbmAdapter
from universal_brain import load_encoder, load_processor

SIZE = "tiny"
DURATION = 1.0
TASK = "eyes: closed / open"

# --- load recording ---
data = np.load("muse_session.npz")
samples = data["samples"]           # (n, 4) at 256 Hz
onsets = data["onsets"]             # s from first sample
labels = data["labels"] - 1         # 0 / 1


# --- fixup: convert raw LSL timestamps to relative seconds from recording start ---
L = samples.shape[0] / 256.0            # recording length in seconds
D = onsets[-1] - onsets[0]              # span from first to last onset
offset = L - D - 10.0                   # warmup + user pause before trial 1
print(f"onset fixup: L={L:.1f}s D={D:.1f}s offset={offset:.1f}s")
onsets = onsets - onsets[0] + offset

recording_seconds = samples.shape[0] / 256.0
print(f"Recording: {samples.shape[0]} samples, {recording_seconds:.1f} s, "
      f"{len(labels)} trials")

# --- adapter: one long Raw at 200 Hz, 4 channels, MNI305 montage ---
adapter = MuseToUbmAdapter(MuseConfig(
    window_seconds=recording_seconds,
    max_buffer_windows=1.0,
))
adapter.ingest_chunk(samples)
raw = adapter.process_window()
if raw is None:
    raise SystemExit("Adapter returned None — check recording length.")
print("Raw:", raw.get_data().shape, raw.info["sfreq"])

# --- keep trials inside the recording ---
valid = (onsets >= 0) & (onsets + DURATION <= raw.times[-1])
onsets = onsets[valid]
labels = labels[valid]
print("Valid trials:", len(labels))

# --- UBM processor: 1 s windows at each onset ---
processor = load_processor(SIZE, device="eeg")
inputs = {"eeg": processor(raw, starts=onsets.tolist(), duration=DURATION)}
print("x:", inputs["eeg"]["x"].shape)
print("channel_positions:", inputs["eeg"]["channel_positions"].shape)

# --- encoder ---
torch_device = "cuda" if torch.cuda.is_available() else "cpu"
encoder = load_encoder(SIZE, device="eeg").to(torch_device)
with torch.no_grad():
    tokens = {"eeg": encoder(**inputs["eeg"])}
print("tokens:", tokens["eeg"].shape)

# --- features ---
features = {
    ("EEG", "signal"): inputs["eeg"]["x"].flatten(1).numpy(),
    (f"EEG", f"Universal Brain Model ({SIZE})"): tokens["eeg"].flatten(1).numpy(),
}

# --- decoding ---
tasks = {TASK: np.ones(len(labels), dtype=bool)}

folds = StratifiedKFold(5, shuffle=True, random_state=0)
scores = {
    (task, *name): cross_val_score(
        make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(0, 6, 7))),
        values[keep],
        labels[keep],
        cv=folds,
    )
    for task, keep in tasks.items()
    for name, values in features.items()
}

for key, s in scores.items():
    print(f"{key}: {s.mean():.1%} ± {s.std():.1%}")

# --- plot ---
keys = list(scores.keys())
means = [scores[k].mean() * 100 for k in keys]
stds = [scores[k].std() * 100 for k in keys]
names = [f"{k[1]} / {k[2]}" for k in keys]

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(range(len(keys)), means, yerr=stds, capsize=5)
ax.set_xticks(range(len(keys)))
ax.set_xticklabels(names, rotation=15, ha="right")
ax.set_ylabel("accuracy (%)")
ax.set_ylim(40, 100)
ax.axhline(50, color="gray", linestyle="--", linewidth=0.8, label="chance")
ax.set_title(f"Muse 2 decoding — {TASK}")
plt.tight_layout()
plt.savefig("decode_muse.png", dpi=150)
print("Saved decode_muse.png")