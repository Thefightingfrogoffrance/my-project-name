import uuid
import numpy as np
from pylsl import (
    StreamInlet, StreamInfo, StreamOutlet,
    local_clock, resolve_streams,
)

TRIAL_SECONDS = 5.0
REST_SECONDS = 5.0
N_PER_CLASS = 20
LABELS = {1: "EYES CLOSED", 2: "EYES OPEN (look at a point)"}

# --- find the Muse EEG stream (pylsl >= 1.20 API) ---
streams = [s for s in resolve_streams(wait_time=5.0) if s.type() == "EEG"]
if not streams:
    raise SystemExit(
        "No EEG LSL stream.\n"
        "Start the Muse 2 bridge first:\n"
        "  muselsl stream --address 00:55:DA:B0:29:2C"
    )

inlet = StreamInlet(streams[0])
info = inlet.info()
print(f"Stream: {info.name()} | {info.channel_count()} ch | {info.nominal_srate()} Hz")
if info.channel_count() < 4:
    raise SystemExit("Expected at least 4 EEG channels.")

marker_info = StreamInfo("MuseMarkers", "Markers", 1, 0, "int32", str(uuid.uuid4()))
marker_outlet = StreamOutlet(marker_info)

samples = []
first_ts = None
events = []


def pull_for(seconds):
    global first_ts
    end = local_clock() + seconds
    while local_clock() < end:
        chunk, ts = inlet.pull_chunk(timeout=0.1, max_samples=256)
        if not chunk:
            continue
        arr = np.asarray(chunk, dtype=np.float64)
        if arr.shape[1] > 4:
            arr = arr[:, :4]
        samples.append(arr)
        if first_ts is None and ts:
            first_ts = ts[0]


def trial(label):
    t0 = local_clock()
    marker_outlet.push_sample([label], t0)
    events.append((label, t0))
    pull_for(TRIAL_SECONDS)
    pull_for(REST_SECONDS)


print("Warming up EEG stream...")
pull_for(2.0)

order = np.array([1, 2] * N_PER_CLASS)
np.random.default_rng(0).shuffle(order)

for i, label in enumerate(order, 1):
    print(f"\nTrial {i}/{len(order)}: {LABELS[label]}")
    input("Press Enter to start...")
    trial(int(label))

data = np.concatenate(samples, axis=0)
onsets = np.array([t - first_ts for _, t in events])
labels = np.array([label for label, _ in events])

np.savez_compressed(
    "muse_session.npz",
    samples=data,
    onsets=onsets,
    labels=labels,
)
print(f"\nSaved muse_session.npz: {data.shape[0]} samples, {len(labels)} trials")