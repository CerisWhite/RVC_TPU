import multiprocessing
import os
import sys
import traceback
import librosa
import numpy as np
from scipy import signal
from scipy.io import wavfile

# Audio loading function
def load_audio(file_path, sr):
    """Load audio file and resample to target sample rate"""
    try:
        audio, _ = librosa.load(file_path, sr=sr, mono=True)
        return audio
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None

# Simple voice activity detection
def simple_vad(audio, sr, frame_length=2048, hop_length=512, threshold_db=-40):
    """Simple VAD based on energy threshold"""
    # Convert to dB
    energy = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    energy_db = librosa.power_to_db(energy, ref=np.max)
    
    # Find segments above threshold
    segments = []
    in_segment = False
    start = 0
    
    for i, e in enumerate(energy_db):
        if e > threshold_db and not in_segment:
            start = i * hop_length
            in_segment = True
        elif e <= threshold_db and in_segment:
            end = i * hop_length
            if end - start > sr * 0.5:  # Minimum 0.5 seconds
                segments.append((start, end))
            in_segment = False
    
    # Handle last segment
    if in_segment:
        end = len(audio)
        if end - start > sr * 0.5:
            segments.append((start, end))
    
    return segments

def process_audio_segment(audio, sr, target_length=3.7, overlap=0.3, max_amplitude=0.9):
    """Process audio segment into fixed-length chunks"""
    chunks = []
    chunk_samples = int(sr * target_length)
    hop_samples = int(sr * (target_length - overlap))
    
    # Apply high-pass filter
    sos = signal.butter(5, 48, 'hp', fs=sr, output='sos')
    audio = signal.sosfilt(sos, audio)
    
    # Split into chunks
    for start in range(0, len(audio) - chunk_samples + 1, hop_samples):
        chunk = audio[start:start + chunk_samples]
        
        # Normalize
        max_val = np.abs(chunk).max()
        if max_val > 2.5:  # Skip clipped audio
            continue
        if max_val > 0:
            chunk = chunk / max_val * max_amplitude
            
        chunks.append(chunk)
    
    # Handle last chunk if significant
    remaining = len(audio) % hop_samples
    if remaining > sr * 0.5:  # More than 0.5 seconds
        chunk = audio[-remaining:]
        max_val = np.abs(chunk).max()
        if max_val <= 2.5 and max_val > 0:
            chunk = chunk / max_val * max_amplitude
            chunks.append(chunk)
    
    return chunks

def process_file(args):
    """Process a single audio file"""
    file_path, file_idx, output_dir, sr, target_length, overlap = args
    gt_wavs_dir = os.path.join(output_dir, "0_gt_wavs")
    wavs16k_dir = os.path.join(output_dir, "1_16k_wavs")
    
    try:
        # Load audio
        audio = load_audio(file_path, sr)
        if audio is None:
            return f"{file_path}\t-> Failed to load"
        
        # Find voice segments
        segments = simple_vad(audio, sr)
        if not segments:
            return f"{file_path}\t-> No voice detected"
        
        # Process each segment
        chunk_idx = 0
        for start, end in segments:
            segment = audio[start:end]
            chunks = process_audio_segment(segment, sr, target_length, overlap)
            
            for chunk in chunks:
                # Save at original sample rate
                wavfile.write(
                    os.path.join(gt_wavs_dir, f"{file_idx}_{chunk_idx}.wav"),
                    sr,
                    chunk.astype(np.float32)
                )
                
                # Resample to 16kHz and save
                chunk_16k = librosa.resample(chunk, orig_sr=sr, target_sr=16000)
                wavfile.write(
                    os.path.join(wavs16k_dir, f"{file_idx}_{chunk_idx}.wav"),
                    16000,
                    chunk_16k.astype(np.float32)
                )
                
                chunk_idx += 1
        
        return f"{file_path}\t-> Success ({chunk_idx} chunks)"
        
    except Exception as e:
        return f"{file_path}\t-> Error: {traceback.format_exc()}"

def main():
    if len(sys.argv) < 3:
        print("Usage: python preprocess.py <name> <path/to/dataset> [sample_rate] [n_processes] [target_length]")
        sys.exit(1)
    
    name = sys.argv[1]
    dataset_path = sys.argv[2]
    sr = int(sys.argv[3]) if len(sys.argv) > 3 else 44100
    n_processes = int(sys.argv[4]) if len(sys.argv) > 4 else multiprocessing.cpu_count()
    target_length = float(sys.argv[5]) if len(sys.argv) > 5 else 3.7
    overlap = 0.3
    
    # Create output directories
    output_dir = os.path.join("project", name, "preprocess")
    gt_wavs_dir = os.path.join(output_dir, "0_gt_wavs")
    wavs16k_dir = os.path.join(output_dir, "1_16k_wavs")
    
    os.makedirs(gt_wavs_dir, exist_ok=True)
    os.makedirs(wavs16k_dir, exist_ok=True)
    
    # Create log file
    log_file = os.path.join(output_dir, "preprocess.log")
    
    # Get all audio files
    audio_extensions = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
    audio_files = []
    
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if os.path.splitext(file)[1].lower() in audio_extensions:
                audio_files.append(os.path.join(root, file))
    
    if not audio_files:
        print(f"No audio files found in {dataset_path}")
        sys.exit(1)
    
    print(f"Found {len(audio_files)} audio files")
    print(f"Using {n_processes} processes")
    print(f"Sample rate: {sr} Hz")
    print(f"Target length: {target_length} seconds")
    
    # Prepare arguments for multiprocessing
    process_args = [
        (file_path, idx, output_dir, sr, target_length, overlap)
        for idx, file_path in enumerate(audio_files)
    ]
    
    # Process files
    with open(log_file, 'w') as f:
        f.write(f"Preprocessing {name}\n")
        f.write(f"Dataset: {dataset_path}\n")
        f.write(f"Sample rate: {sr} Hz\n")
        f.write(f"Files: {len(audio_files)}\n\n")
        
        with multiprocessing.Pool(n_processes) as pool:
            results = pool.map(process_file, process_args)
            
        for result in results:
            print(result)
            f.write(result + '\n')
    
    print(f"\nPreprocessing complete. Output saved to {output_dir}")

if __name__ == "__main__":
    main()