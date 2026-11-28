import mne
from mne.datasets import eegbci
from mne.io import read_raw_edf

# =====================================================================
# RHEO-CORE // MODULE 1: REAL-TIME STREAM ACQUISITION (OFFLINE EDGE)
# =====================================================================

def load_human_motor_eeg(subject_id: int = 1, runs=(4,)):
    """
    Loads real clinical 64-channel human EEG data (PhysioNet Motor Imagery).
    Run 4 = Subject imagining opening/closing Left vs. Right fist.
    """
    mne.set_log_level("WARNING")
    raw_fnames = eegbci.load_data(subject_id, list(runs), update_path=True)
    raw = read_raw_edf(raw_fnames.pop(0), preload=True)
    eegbci.standardize(raw)
    
    # Select motor cortex channels (C3 = Left hemisphere, Cz = Center, C4 = Right hemisphere)
    motor_channels = ["C3", "Cz", "C4"]
    raw.pick(motor_channels)
    return raw

def stream_packets(raw, chunk_duration_ms: int = 50):
    """
    Simulates a live hardware sensor streaming fixed-size packets in real time.
    Crucial for proving <100ms causal latency (no peeking at future data).
    """
    sfreq = int(raw.info["sfreq"])  # 160 Hz sampling rate
    samples_per_chunk = int(sfreq * (chunk_duration_ms / 1000.0))
    data, times = raw.get_data(return_times=True)
    
    total_samples = len(times) if len(data.shape) > 1 else len(times)
    for start_idx in range(0, total_samples - samples_per_chunk, samples_per_chunk):
        end_idx = start_idx + samples_per_chunk
        yield times.item(start_idx), data[:, start_idx:end_idx]

if __name__ == "__main__":
    print("[RHEO-CORE] Initializing offline human motor cortex dataset...")
    eeg_stream = load_human_motor_eeg(subject_id=1, runs=(4,))
    print(f"[SUCCESS] Loaded channels: {eeg_stream.ch_names} @ {eeg_stream.info['sfreq']} Hz\n")
    
    print("[STREAM TEST] Simulating live 50ms sensor packets from Motor Cortex (C3, Cz, C4):")
    for i, (timestamp, packet) in enumerate(stream_packets(eeg_stream, chunk_duration_ms=50)):
        num_samples = len(packet.T)
        print(f"Packet {i+1:02d} | Time: {timestamp:6.2f}s | Shape: {packet.shape} (3 sensors x {num_samples} samples)")
        if i >= 9:
            break
