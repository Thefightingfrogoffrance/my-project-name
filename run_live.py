#!/usr/bin/env python3
"""One-file live runner: Muse 2 -> UBM embeddings, 5 per 40 s cycle."""
import warnings
import numpy as np
import torch
from pylsl import StreamInlet, resolve_streams
from adapter import MuseConfig, MuseToUbmAdapter
from universal_brain import load_encoder, load_processor

warnings.filterwarnings("ignore", message="Fiducial point nasion not found")

MODEL = "tiny"
WINDOW_SEC = 40.0
SUBWINDOW_SEC = 8.0


def find_eeg_stream():
    streams = resolve_streams(wait_time=5.0)
    eeg = [s for s in streams if s.type() == "EEG"]
    if not eeg:
        raise SystemExit(
            "No EEG LSL stream.\n"
            "Start the Muse 2 bridge:\n"
            "  muselsl stream --address 00:55:DA:B0:29:2C"
        )
    return eeg[0]


def main():
    stream = find_eeg_stream()
    print(f"Stream: {stream.name()} | {stream.channel_count()} ch | "
          f"{stream.nominal_srate()} Hz")

    inlet = StreamInlet(stream)
    processor = load_processor(MODEL, device="eeg")
    encoder = load_encoder(MODEL, device="eeg")
    adapter = MuseToUbmAdapter(MuseConfig(window_seconds=WINDOW_SEC))

    n_windows = int(WINDOW_SEC / SUBWINDOW_SEC)
    starts = [i * SUBWINDOW_SEC for i in range(n_windows)]

    print(f"Buffering {WINDOW_SEC:.0f} s -> {n_windows} embeddings per cycle. Ctrl+C to stop.\n")

    cycle = 0
    try:
        while True:
            while not adapter.ready():
                samples, _ = inlet.pull_chunk(timeout=0.5, max_samples=256)
                if samples:
                    arr = np.asarray(samples, dtype=np.float64)
                    if arr.shape[1] > 4:
                        arr = arr[:, :4]
                    adapter.ingest_chunk(arr)

            raw = adapter.process_window()
            if raw is None:
                continue

            inputs = processor(raw, starts=starts, duration=SUBWINDOW_SEC)
            with torch.no_grad():
                tokens = encoder(**inputs)
            emb = tokens.mean(dim=1).cpu().numpy()

            cycle += 1
            print(f"[cycle {cycle}] shape {emb.shape}")
            for i in range(n_windows):
                first4 = " ".join(f"{v:+.3f}" for v in emb[i, :4])
                print(f"  {starts[i]:4.0f}-{starts[i]+SUBWINDOW_SEC:4.0f}s  [{first4} ...]")
            print()
    except KeyboardInterrupt:
        print(f"\nStopped after {cycle} cycles.")


if __name__ == "__main__":
    main()