import numpy as np
from adapter import MuseToUbmAdapter


def main():
    adapter = MuseToUbmAdapter()

    # Fake 10 Hz sine wave, 2048 samples, 4 channels
    t = np.arange(2048) / 256.0
    sine4 = np.repeat(np.sin(2 * np.pi * 10 * t)[:, None], 4, axis=1)

    adapter.ingest_chunk(sine4)
    raw = adapter.process_window()

    assert raw is not None, "process_window returned None"
    assert raw.info["sfreq"] == 200.0, f"sfreq is {raw.info['sfreq']}"
    assert raw.n_times == 1600, f"n_times is {raw.n_times}"
    assert raw.ch_names == ["TP9", "AF7", "AF8", "TP10"], raw.ch_names
    assert raw.get_data().shape == (4, 1600), raw.get_data().shape

    print("SUCCESS:", raw.get_data().shape, "sfreq =", raw.info["sfreq"])


if __name__ == "__main__":
    main()