from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from math import gcd
from types import MappingProxyType
from typing import Deque, Mapping, Optional, Tuple

import mne
import numpy as np
from scipy.signal import resample_poly


@dataclass(frozen=True)
class MuseConfig:
    raw_sfreq: float = 256.0
    target_sfreq: float = 200.0
    window_seconds: float = 8.0
    channel_names: Tuple[str, ...] = ("TP9", "AF7", "AF8", "TP10")
    channel_positions: Mapping[str, Tuple[float, float, float]] = field(
        default_factory=lambda: MappingProxyType({
            "TP9":  (-0.07, -0.02, -0.04),
            "AF7":  (-0.04,  0.08,  0.04),
            "AF8":  ( 0.04,  0.08,  0.04),
            "TP10": ( 0.07, -0.02, -0.04),
        })
    )
    coord_frame: str = "mri"          # MNI305; verify against UBM expectation
    max_buffer_windows: float = 2.0   # cap memory

    @property
    def raw_window_samples(self) -> int:
        return int(round(self.raw_sfreq * self.window_seconds))

    @property
    def target_window_samples(self) -> int:
        return int(round(self.target_sfreq * self.window_seconds))


class MuseToUbmAdapter:
    """Stateful, thread-safe bridge: Muse LSL (256 Hz, 4 ch) -> UBM Raw (200 Hz, 8 s)."""

    def __init__(self, config: Optional[MuseConfig] = None) -> None:
        self._cfg = config or MuseConfig()
        self._lock = threading.Lock()
        self._buffer: Deque[np.ndarray] = deque()
        self._buffered_samples = 0

        g = gcd(int(self._cfg.target_sfreq), int(self._cfg.raw_sfreq))
        self._up = int(self._cfg.target_sfreq) // g      # 25
        self._down = int(self._cfg.raw_sfreq) // g       # 32

        self._expected_raw = self._cfg.raw_window_samples       # 2048
        self._expected_out = self._cfg.target_window_samples    # 1600
        self._max_samples = int(self._expected_raw * self._cfg.max_buffer_windows)

        self._input_info = self._make_info(self._cfg.raw_sfreq)     # 256 Hz
        self._output_info = self._make_info(self._cfg.target_sfreq) # 200 Hz  <-- the fix

    def _make_info(self, sfreq: float) -> mne.Info:
        info = mne.create_info(
            ch_names=list(self._cfg.channel_names),
            sfreq=sfreq,
            ch_types="eeg",
        )
        montage = mne.channels.make_dig_montage(
            ch_pos=dict(self._cfg.channel_positions),
            coord_frame=self._cfg.coord_frame,
        )
        info.set_montage(montage)
        return info

    # ---------- ingestion ----------
    def ingest_chunk(self, samples: np.ndarray) -> None:
        """Accept (n_samples, 4) chunk or (4,) single sample."""
        arr = np.asarray(samples, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        if arr.ndim != 2 or arr.shape[1] != len(self._cfg.channel_names):
            raise ValueError(
                f"Expected (*, {len(self._cfg.channel_names)}) samples, got {arr.shape}"
            )
        with self._lock:
            self._buffer.append(arr)
            self._buffered_samples += arr.shape[0]
            while self._buffered_samples > self._max_samples and self._buffer:
                dropped = self._buffer.popleft()
                self._buffered_samples -= dropped.shape[0]
                # optionally: warnings.warn("buffer overflow; dropped oldest samples")

    def ingest_sample(self, sample: np.ndarray) -> None:
        self.ingest_chunk(sample)

    # ---------- processing ----------
    def _pop_window_locked(self) -> Optional[np.ndarray]:
        if self._buffered_samples < self._expected_raw:
            return None
        need = self._expected_raw
        parts = []
        while need > 0:
            chunk = self._buffer.popleft()
            take = min(need, chunk.shape[0])
            parts.append(chunk[:take])
            if take < chunk.shape[0]:
                self._buffer.appendleft(chunk[take:])
            need -= take
        self._buffered_samples -= self._expected_raw
        return np.concatenate(parts, axis=0)  # (2048, 4)

    def process_window(self) -> Optional[mne.io.RawArray]:
        with self._lock:
            window = self._pop_window_locked()
        if window is None:
            return None

        raw_data = window.T                    # (4, 2048)

        # 256 -> 200 Hz = 25/32, deterministic polyphase FIR
        resampled = resample_poly(
            raw_data, self._up, self._down, axis=-1, padtype="line"
        )
        if resampled.shape[1] != self._expected_out:     # safety for exactness
            resampled = resampled[:, : self._expected_out]

        # Output info MUST say 200 Hz (montage is preserved in the copy)
        return mne.io.RawArray(
            resampled, self._output_info.copy(), verbose="ERROR"
        )

    def available_windows(self) -> int:
        with self._lock:
            return self._buffered_samples // self._expected_raw