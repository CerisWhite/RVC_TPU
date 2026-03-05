"""
RVC v2 Voice Conversion Inference Pipeline.
Usage: python inference.py <name> <input.wav> <output.wav> [options]
Options:
  --transpose N    Pitch shift in semitones (default: 0)
  --f0-method M    F0 extraction method: crepe, pyin (default: crepe)
  --index-rate R   Feature index retrieval rate 0-1 (default: 0.0)
  --device D       Force device: tpu, gpu, cpu (default: auto)
  --sr SR          Target sample rate key: 32k, 40k, 48k (default: auto from checkpoint)
"""

import os
import sys
import json
import glob
import argparse
import logging

import numpy as np
import torch
import librosa
import soundfile as sf
from scipy import signal

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sr2sr = {"32k": 32000, "40k": 40000, "48k": 48000}


def get_device(force=None):
    """Get the best available device (TPU > GPU > CPU)"""
    if force:
        if force == "tpu":
            import torch_xla
            return torch_xla.device(), "tpu"
        elif force == "gpu":
            return torch.device("cuda:0"), "gpu"
        else:
            return torch.device("cpu"), "cpu"

    try:
        import torch_xla
        device = torch_xla.device()
        print(f"Using TPU: {device}")
        return device, "tpu"
    except ImportError:
        pass
    except Exception:
        pass

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        return device, "gpu"

    print("Using CPU")
    return torch.device("cpu"), "cpu"


def load_checkpoint(project_dir, device):
    """Load model from checkpoint directory. Prefers slim checkpoints."""
    checkpoint_dir = os.path.join(project_dir, "checkpoints")

    # Try slim checkpoint first
    slim_files = sorted(glob.glob(os.path.join(checkpoint_dir, "slim_G_*.pth")))
    if slim_files:
        path = slim_files[-1]
        logger.info(f"Loading slim checkpoint: {path}")
        data = torch.load(path, map_location="cpu")
        config = data["config"]
        sr_key = data.get("sr", config.get("sr", "48k"))

        from models import SynthesizerTrnMs768NSFsid
        model = SynthesizerTrnMs768NSFsid(
            config["spec_channels"], config["segment_size"],
            **{k: v for k, v in config.items()
               if k not in ("spec_channels", "segment_size", "sr", "is_half")},
            sr=sr_key, is_half=config.get("is_half", False),
        )
        # Load weights (strict=False since enc_q is excluded)
        model.load_state_dict(data["model"], strict=False)
        model = model.to(device)
        model.eval()
        return model, sr_key

    # Fall back to full checkpoint
    g_files = sorted(glob.glob(os.path.join(checkpoint_dir, "G_*.pth")))
    if not g_files:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")

    path = g_files[-1]
    logger.info(f"Loading full checkpoint: {path}")
    data = torch.load(path, map_location="cpu")

    # Need to determine config — check project config or default to 48k
    project_config_path = os.path.join(project_dir, "config.json")
    sr_key = "48k"
    if os.path.exists(project_config_path):
        with open(project_config_path) as f:
            proj_config = json.load(f)
        # Try to infer sr from preprocessing config
        sr_key = proj_config.get("target_sr", "48k")

    config_path = os.path.join("models", "configs", f"{sr_key}.json")
    with open(config_path) as f:
        cfg = json.load(f)

    from models import SynthesizerTrnMs768NSFsid
    model = SynthesizerTrnMs768NSFsid(
        cfg["data"]["filter_length"] // 2 + 1,
        cfg["train"]["segment_size"] // cfg["data"]["hop_length"],
        **cfg["model"],
        sr=sr_key, is_half=cfg["train"]["fp16_run"],
    )
    model.load_state_dict(data["model"], strict=False)
    model = model.to(device)
    model.eval()
    return model, sr_key


def extract_f0(audio, sr=16000, method="crepe", device=None, device_name="cpu"):
    """Extract F0 from audio."""
    if method == "crepe":
        try:
            import torchcrepe
            audio_tensor = torch.from_numpy(audio.copy()).float().unsqueeze(0)
            if device is not None:
                audio_tensor = audio_tensor.to(device)
            model = 'full' if device_name != "cpu" else 'tiny'
            batch_size = 1024 if device_name != "cpu" else 64

            f0, pd = torchcrepe.predict(
                audio_tensor, sr, 160, 50, 1100, model,
                batch_size=batch_size, device=device, return_periodicity=True,
            )
            if device_name == "tpu":
                import torch_xla
                torch_xla.sync()

            pd = torchcrepe.filter.median(pd, 3)
            f0 = torchcrepe.filter.mean(f0, 3)
            f0[pd < 0.1] = 0
            f0 = f0[0].cpu().numpy()
            if len(f0) > 1:
                f0 = f0[1:]
            return f0
        except ImportError:
            logger.warning("torchcrepe not installed, falling back to pyin")
            method = "pyin"

    # pyin fallback
    f0, voiced_flag, voiced_probs = librosa.pyin(
        audio, fmin=50, fmax=1100, sr=sr, hop_length=160, fill_na=0
    )
    f0 = np.nan_to_num(f0)
    return f0


def extract_features(audio_path, device=None, device_name="cpu"):
    """Extract features using HuBERT or mel-spectrogram fallback."""
    # Try HuBERT first
    try:
        from extract import extract_features_hubert
        features = extract_features_hubert(audio_path, device, device_name)
        if features is not None:
            return features
    except ImportError:
        pass

    # Mel-spectrogram fallback
    from extract import extract_features_simple
    return extract_features_simple(audio_path)


def coarse_f0(f0, f0_bin=256, f0_min=50.0, f0_max=1100.0):
    """Convert F0 to coarse representation."""
    f0_mel_min = 1127 * np.log(1 + f0_min / 700)
    f0_mel_max = 1127 * np.log(1 + f0_max / 700)
    f0_mel = 1127 * np.log(1 + f0 / 700)
    f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * (f0_bin - 2) / (f0_mel_max - f0_mel_min) + 1
    f0_mel[f0_mel <= 1] = 1
    f0_mel[f0_mel > f0_bin - 1] = f0_bin - 1
    return np.rint(f0_mel).astype(int)


def transpose_f0(f0, semitones):
    """Transpose F0 by semitones."""
    if semitones == 0:
        return f0
    factor = 2 ** (semitones / 12)
    f0_transposed = f0.copy()
    f0_transposed[f0_transposed > 0] *= factor
    return f0_transposed


def infer(name, input_path, output_path, transpose=0, f0_method="crepe",
          index_rate=0.0, force_device=None, sr_key=None):
    device, device_name = get_device(force_device)

    # Load model
    project_dir = os.path.join("project", name)
    model, model_sr_key = load_checkpoint(project_dir, device)

    if sr_key is None:
        sr_key = model_sr_key

    target_sr = sr2sr.get(sr_key, 48000)
    logger.info(f"Model sample rate: {sr_key} ({target_sr}Hz)")

    # Load and preprocess input audio
    logger.info(f"Loading input: {input_path}")
    audio_16k = librosa.load(input_path, sr=16000, mono=True)[0]

    # Apply high-pass filter
    sos = signal.butter(5, 48, 'hp', fs=16000, output='sos')
    audio_16k = signal.sosfilt(sos, audio_16k)

    # Extract F0
    logger.info(f"Extracting F0 ({f0_method})...")
    f0 = extract_f0(audio_16k, sr=16000, method=f0_method, device=device, device_name=device_name)

    # Transpose
    f0 = transpose_f0(f0, transpose)
    f0_coarse = coarse_f0(f0)

    # Extract features
    logger.info("Extracting features...")
    # Save temp file for feature extraction
    temp_path = input_path  # use original path
    features = extract_features(temp_path, device, device_name)
    if features is None:
        print("Failed to extract features")
        sys.exit(1)

    # Upsample features 2x to match hop rate
    features = np.repeat(features, 2, axis=0)

    # Optional: FAISS index retrieval
    if index_rate > 0:
        index_path = os.path.join(project_dir, "total_fea.npy")
        if os.path.exists(index_path):
            logger.info(f"Applying feature index retrieval (rate={index_rate})")
            try:
                import faiss
                big_npy = np.load(index_path)
                n_features = big_npy.shape[1]
                index = faiss.IndexFlatL2(n_features)
                index.add(big_npy)
                _, I = index.search(features[:, :n_features], 1)
                retrieved = big_npy[I.squeeze()]
                features[:, :n_features] = (
                    (1 - index_rate) * features[:, :n_features] +
                    index_rate * retrieved
                )
            except ImportError:
                logger.warning("faiss not installed, skipping index retrieval")
        else:
            logger.warning(f"Index file not found: {index_path}")

    # Align lengths
    min_len = min(len(f0), len(f0_coarse), features.shape[0])
    f0 = f0[:min_len]
    f0_coarse = f0_coarse[:min_len]
    features = features[:min_len]

    # Prepare tensors
    phone = torch.FloatTensor(features).unsqueeze(0).to(device)
    phone_lengths = torch.LongTensor([min_len]).to(device)
    pitch = torch.LongTensor(f0_coarse).unsqueeze(0).to(device)
    pitchf = torch.FloatTensor(f0).unsqueeze(0).to(device)
    sid = torch.LongTensor([0]).to(device)

    # Run inference
    logger.info("Running inference...")
    with torch.no_grad():
        if device_name == "tpu":
            with torch.autocast("xla", dtype=torch.bfloat16):
                audio_out, _, _ = model.infer(phone, phone_lengths, pitch, pitchf, sid)
            import torch_xla
            torch_xla.sync()
        elif device_name == "gpu":
            with torch.autocast("cuda", dtype=torch.float16):
                audio_out, _, _ = model.infer(phone, phone_lengths, pitch, pitchf, sid)
        else:
            audio_out, _, _ = model.infer(phone, phone_lengths, pitch, pitchf, sid)

    audio_out = audio_out.squeeze(0).squeeze(0).cpu().float().numpy()

    # RMS matching
    input_audio_target_sr = librosa.load(input_path, sr=target_sr, mono=True)[0]
    rms_input = np.sqrt(np.mean(input_audio_target_sr ** 2))
    rms_output = np.sqrt(np.mean(audio_out ** 2))
    if rms_output > 0:
        audio_out = audio_out * (rms_input / rms_output)

    # Clip to prevent clipping
    audio_out = np.clip(audio_out, -1.0, 1.0)

    # Save output
    sf.write(output_path, audio_out, target_sr)
    logger.info(f"Output saved: {output_path} ({len(audio_out) / target_sr:.2f}s)")


def main():
    parser = argparse.ArgumentParser(description="RVC v2 Voice Conversion Inference")
    parser.add_argument("name", help="Project name")
    parser.add_argument("input", help="Input audio file path")
    parser.add_argument("output", help="Output audio file path")
    parser.add_argument("--transpose", type=int, default=0,
                        help="Pitch shift in semitones (default: 0)")
    parser.add_argument("--f0-method", default="crepe", choices=["crepe", "pyin"],
                        help="F0 extraction method (default: crepe)")
    parser.add_argument("--index-rate", type=float, default=0.0,
                        help="Feature index retrieval rate 0-1 (default: 0.0)")
    parser.add_argument("--device", default=None, choices=["tpu", "gpu", "cpu"],
                        help="Force device (default: auto)")
    parser.add_argument("--sr", default=None, choices=["32k", "40k", "48k"],
                        help="Target sample rate (default: from checkpoint)")

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Input file not found: {args.input}")
        sys.exit(1)

    project_dir = os.path.join("project", args.name)
    if not os.path.exists(project_dir):
        print(f"Project not found: {project_dir}")
        sys.exit(1)

    infer(
        args.name, args.input, args.output,
        transpose=args.transpose,
        f0_method=args.f0_method,
        index_rate=args.index_rate,
        force_device=args.device,
        sr_key=args.sr,
    )


if __name__ == "__main__":
    main()
