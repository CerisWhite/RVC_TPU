"""
RVC v2 Training Script with TPU/XLA support.
Usage: python train.py <name> <epochs> <target_sr> <save_freq>
  target_sr: 32k, 40k, or 48k
  save_freq: save checkpoint every N epochs
"""

import os
import sys
import json
import time
import glob
import traceback
import logging
from random import shuffle

import numpy as np
import torch
import torch.utils.data
from torch.nn import functional as F
from torch.utils.data import DataLoader
from scipy.io import wavfile

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─── Device setup ────────────────────────────────────────────────────────────

def get_device():
    """Get the best available device (TPU > GPU > CPU)"""
    device_name = "cpu"
    try:
        import torch_xla
        device = torch_xla.device()
        device_name = "tpu"
        print(f"Using TPU: {device}")
        return device, device_name
    except ImportError:
        pass
    except Exception as e:
        print(f"TPU available but failed to initialize: {e}")

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        device_name = "gpu"
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        return device, device_name

    device = torch.device("cpu")
    print("Using CPU")
    return device, device_name


# ─── Config loader ───────────────────────────────────────────────────────────

class HParams:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, dict):
                v = HParams(**v)
            self[k] = v

    def keys(self):
        return self.__dict__.keys()

    def items(self):
        return self.__dict__.items()

    def values(self):
        return self.__dict__.values()

    def __len__(self):
        return len(self.__dict__)

    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        return setattr(self, key, value)

    def __contains__(self, key):
        return key in self.__dict__

    def __repr__(self):
        return self.__dict__.__repr__()

    def get(self, key, default=None):
        return self.__dict__.get(key, default)


def load_config(sr_key):
    config_path = os.path.join("models", "configs", f"{sr_key}.json")
    with open(config_path) as f:
        data = json.load(f)
    return HParams(**data)


# ─── Dataset ─────────────────────────────────────────────────────────────────

def load_wav_to_torch(full_path):
    sr, data = wavfile.read(full_path)
    return torch.FloatTensor(data.astype(np.float32)), sr


class TrainingDataset(torch.utils.data.Dataset):
    """
    Loads preprocessed data: gt_wavs, features, f0, f0nsf.
    Adapted from TextAudioLoaderMultiNSFsid.
    """

    def __init__(self, project_dir, hparams):
        self.sampling_rate = hparams.sampling_rate
        self.filter_length = hparams.filter_length
        self.hop_length = hparams.hop_length
        self.win_length = hparams.win_length

        preprocess_dir = os.path.join(project_dir, "preprocess")
        gt_dir = os.path.join(preprocess_dir, "0_gt_wavs")
        feature_dir = os.path.join(preprocess_dir, "3_feature768")
        f0_dir = os.path.join(preprocess_dir, "2a_f0")
        f0nsf_dir = os.path.join(preprocess_dir, "2b-f0nsf")

        # Find all files that have all 4 components
        self.items = []
        self.lengths = []

        if not os.path.exists(gt_dir):
            logger.warning(f"gt_wavs directory not found: {gt_dir}")
            return

        for wav_name in sorted(os.listdir(gt_dir)):
            if not wav_name.endswith(".wav"):
                continue
            stem = os.path.splitext(wav_name)[0]
            wav_path = os.path.join(gt_dir, wav_name)
            feat_path = os.path.join(feature_dir, stem + ".npy")
            f0_path = os.path.join(f0_dir, stem + ".npy")
            f0nsf_path = os.path.join(f0nsf_dir, stem + ".npy")

            if all(os.path.exists(p) for p in [feat_path, f0_path, f0nsf_path]):
                self.items.append((wav_path, feat_path, f0_path, f0nsf_path))
                self.lengths.append(os.path.getsize(wav_path) // (3 * self.hop_length))

        logger.info(f"Found {len(self.items)} training items")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        wav_path, feat_path, f0_path, f0nsf_path = self.items[index]

        # Load features
        phone = np.load(feat_path)
        phone = np.repeat(phone, 2, axis=0)  # upsample features 2x to match hop
        n_num = min(phone.shape[0], 900)
        phone = phone[:n_num, :]
        phone = torch.FloatTensor(phone)

        # Load F0
        pitch = np.load(f0_path)[:n_num]
        pitch = torch.LongTensor(pitch)

        pitchf = np.load(f0nsf_path)[:n_num]
        pitchf = torch.FloatTensor(pitchf)

        # Load audio and compute spectrogram
        audio, sr = load_wav_to_torch(wav_path)
        if sr != self.sampling_rate:
            raise ValueError(f"SR mismatch: {sr} vs {self.sampling_rate}")
        audio_norm = audio.unsqueeze(0)

        # Compute spectrogram on the fly
        from models import spectrogram_torch
        spec = spectrogram_torch(
            audio_norm, self.filter_length, self.sampling_rate,
            self.hop_length, self.win_length, center=False
        )
        spec = torch.squeeze(spec, 0)

        # Align lengths
        len_phone = phone.size(0)
        len_spec = spec.size(-1)
        if len_phone != len_spec:
            len_min = min(len_phone, len_spec)
            len_wav = len_min * self.hop_length
            spec = spec[:, :len_min]
            audio_norm = audio_norm[:, :len_wav]
            phone = phone[:len_min, :]
            pitch = pitch[:len_min]
            pitchf = pitchf[:len_min]

        sid = torch.LongTensor([0])  # single speaker
        return (spec, audio_norm, phone, pitch, pitchf, sid)


class TrainingCollate:
    """Zero-pads model inputs and targets (adapted from TextAudioCollateMultiNSFsid)."""

    def __call__(self, batch):
        _, ids_sorted_decreasing = torch.sort(
            torch.LongTensor([x[0].size(1) for x in batch]), dim=0, descending=True
        )

        max_spec_len = max([x[0].size(1) for x in batch])
        max_wave_len = max([x[1].size(1) for x in batch])
        spec_lengths = torch.LongTensor(len(batch))
        wave_lengths = torch.LongTensor(len(batch))
        spec_padded = torch.FloatTensor(len(batch), batch[0][0].size(0), max_spec_len)
        wave_padded = torch.FloatTensor(len(batch), 1, max_wave_len)
        spec_padded.zero_()
        wave_padded.zero_()

        max_phone_len = max([x[2].size(0) for x in batch])
        phone_lengths = torch.LongTensor(len(batch))
        phone_padded = torch.FloatTensor(len(batch), max_phone_len, batch[0][2].shape[1])
        pitch_padded = torch.LongTensor(len(batch), max_phone_len)
        pitchf_padded = torch.FloatTensor(len(batch), max_phone_len)
        phone_padded.zero_()
        pitch_padded.zero_()
        pitchf_padded.zero_()
        sid = torch.LongTensor(len(batch))

        for i in range(len(ids_sorted_decreasing)):
            row = batch[ids_sorted_decreasing[i]]

            spec = row[0]
            spec_padded[i, :, :spec.size(1)] = spec
            spec_lengths[i] = spec.size(1)

            wave = row[1]
            wave_padded[i, :, :wave.size(1)] = wave
            wave_lengths[i] = wave.size(1)

            phone = row[2]
            phone_padded[i, :phone.size(0), :] = phone
            phone_lengths[i] = phone.size(0)

            pitch = row[3]
            pitch_padded[i, :pitch.size(0)] = pitch
            pitchf = row[4]
            pitchf_padded[i, :pitchf.size(0)] = pitchf

            sid[i] = row[5]

        return (
            phone_padded, phone_lengths, pitch_padded, pitchf_padded,
            spec_padded, spec_lengths, wave_padded, wave_lengths, sid,
        )


class BucketSampler(torch.utils.data.Sampler):
    """Simple bucket sampler for single-device training."""

    def __init__(self, dataset, batch_size, boundaries=None):
        self.dataset = dataset
        self.batch_size = batch_size
        self.boundaries = boundaries or [100, 200, 300, 400, 500, 600, 700, 800, 900]
        self.epoch = 0
        self._create_batches()

    def _create_batches(self):
        # Create buckets
        buckets = [[] for _ in range(len(self.boundaries))]
        for i, length in enumerate(self.dataset.lengths):
            for j, b in enumerate(self.boundaries):
                if length <= b:
                    buckets[j].append(i)
                    break

        # Create batches from buckets
        self.batches = []
        for bucket in buckets:
            if not bucket:
                continue
            shuffle(bucket)
            for i in range(0, len(bucket) - self.batch_size + 1, self.batch_size):
                self.batches.append(bucket[i:i + self.batch_size])

        shuffle(self.batches)

    def set_epoch(self, epoch):
        self.epoch = epoch
        self._create_batches()

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


# ─── Training ────────────────────────────────────────────────────────────────

def save_checkpoint(net_g, net_d, optim_g, optim_d, epoch, checkpoint_dir):
    """Save full training checkpoint."""
    os.makedirs(checkpoint_dir, exist_ok=True)

    torch.save(
        {"model": net_g.state_dict(), "optimizer": optim_g.state_dict(), "epoch": epoch},
        os.path.join(checkpoint_dir, f"G_{epoch}.pth"),
    )
    torch.save(
        {"model": net_d.state_dict(), "optimizer": optim_d.state_dict(), "epoch": epoch},
        os.path.join(checkpoint_dir, f"D_{epoch}.pth"),
    )
    logger.info(f"Saved checkpoint at epoch {epoch}")


def save_slim_checkpoint(net_g, epoch, hps, checkpoint_dir, sr_key):
    """Save inference-only slim checkpoint (no enc_q, half precision)."""
    os.makedirs(checkpoint_dir, exist_ok=True)

    state_dict = {}
    for k, v in net_g.state_dict().items():
        if "enc_q" not in k:
            state_dict[k] = v.half()

    slim_data = {
        "model": state_dict,
        "config": {
            "spec_channels": hps.data.filter_length // 2 + 1,
            "segment_size": hps.train.segment_size // hps.data.hop_length,
            **{k: v for k, v in hps.model.items()},
            "sr": sr_key,
            "is_half": True,
        },
        "epoch": epoch,
        "version": "v2",
        "sr": sr_key,
    }

    path = os.path.join(checkpoint_dir, f"slim_G_{epoch}.pth")
    torch.save(slim_data, path)
    logger.info(f"Saved slim checkpoint: {path}")


def train(name, epochs, sr_key, save_freq):
    device, device_name = get_device()
    hps = load_config(sr_key)

    # ─── Dataset ──────────────────────────────────────────────────────────
    project_dir = os.path.join("project", name)
    dataset = TrainingDataset(project_dir, hps.data)

    if len(dataset) == 0:
        print(f"No training data found in {project_dir}/preprocess/")
        print("Please run preprocess.py and extract.py first.")
        sys.exit(1)

    batch_size = hps.train.batch_size
    sampler = BucketSampler(dataset, batch_size)
    collate_fn = TrainingCollate()

    train_loader = DataLoader(
        dataset,
        num_workers=4 if device_name == "cpu" else 0,
        shuffle=False,
        pin_memory=(device_name == "gpu"),
        collate_fn=collate_fn,
        batch_sampler=sampler,
        persistent_workers=(device_name == "cpu" and 4 > 0),
    )

    # ─── Models ───────────────────────────────────────────────────────────
    from models import (
        SynthesizerTrnMs768NSFsid, MultiPeriodDiscriminatorV2,
        spec_to_mel_torch, mel_spectrogram_torch,
        slice_segments, slice_segments2, rand_slice_segments,
        feature_loss, discriminator_loss, generator_loss, kl_loss,
        clip_grad_value_,
    )

    net_g = SynthesizerTrnMs768NSFsid(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        **{k: v for k, v in hps.model.items()},
        is_half=hps.train.fp16_run,
        sr=sr_key,
    ).to(device)

    net_d = MultiPeriodDiscriminatorV2(hps.model.use_spectral_norm).to(device)

    # ─── Load pretrained weights ──────────────────────────────────────────
    pretrained_g = os.path.join("models", "pretrained_v2", f"f0G{sr_key}.pth")
    pretrained_d = os.path.join("models", "pretrained_v2", f"f0D{sr_key}.pth")

    if os.path.exists(pretrained_g):
        logger.info(f"Loading pretrained G: {pretrained_g}")
        state = torch.load(pretrained_g, map_location="cpu")
        if "model" in state:
            state = state["model"]
        net_g.load_state_dict(state, strict=False)

    if os.path.exists(pretrained_d):
        logger.info(f"Loading pretrained D: {pretrained_d}")
        state = torch.load(pretrained_d, map_location="cpu")
        if "model" in state:
            state = state["model"]
        net_d.load_state_dict(state, strict=False)

    # ─── Optimizers ───────────────────────────────────────────────────────
    optim_g = torch.optim.AdamW(
        net_g.parameters(), hps.train.learning_rate,
        betas=hps.train.betas, eps=hps.train.eps,
    )
    optim_d = torch.optim.AdamW(
        net_d.parameters(), hps.train.learning_rate,
        betas=hps.train.betas, eps=hps.train.eps,
    )

    # ─── Resume from checkpoint ───────────────────────────────────────────
    checkpoint_dir = os.path.join(project_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    start_epoch = 1

    # Try to resume
    g_checkpoints = sorted(glob.glob(os.path.join(checkpoint_dir, "G_*.pth")))
    if g_checkpoints:
        latest_g = g_checkpoints[-1]
        latest_d = latest_g.replace("G_", "D_")
        if os.path.exists(latest_d):
            logger.info(f"Resuming from {latest_g}")
            g_state = torch.load(latest_g, map_location="cpu")
            d_state = torch.load(latest_d, map_location="cpu")
            net_g.load_state_dict(g_state["model"])
            net_d.load_state_dict(d_state["model"])
            optim_g.load_state_dict(g_state["optimizer"])
            optim_d.load_state_dict(d_state["optimizer"])
            start_epoch = g_state["epoch"] + 1

    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(
        optim_g, gamma=hps.train.lr_decay, last_epoch=start_epoch - 2
    )
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(
        optim_d, gamma=hps.train.lr_decay, last_epoch=start_epoch - 2
    )

    # ─── Mixed precision setup ────────────────────────────────────────────
    use_amp = False
    scaler = None

    if device_name == "tpu":
        use_amp = True
    elif device_name == "gpu":
        use_amp = hps.train.fp16_run
        if use_amp:
            scaler = torch.amp.GradScaler("cuda")

    # ─── Training loop ────────────────────────────────────────────────────
    logger.info(f"Starting training: {name}, {epochs} epochs, sr={sr_key}, device={device_name}")
    logger.info(f"  Dataset: {len(dataset)} items, batch_size={batch_size}")
    logger.info(f"  Batches per epoch: {len(train_loader)}")

    global_step = (start_epoch - 1) * len(train_loader)

    for epoch in range(start_epoch, start_epoch + epochs):
        net_g.train()
        net_d.train()
        sampler.set_epoch(epoch)

        epoch_start = time.time()
        epoch_loss_g = 0
        epoch_loss_d = 0
        n_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            (
                phone, phone_lengths, pitch, pitchf,
                spec, spec_lengths, wave, wave_lengths, sid,
            ) = batch

            # Move to device
            phone = phone.to(device)
            phone_lengths = phone_lengths.to(device)
            pitch = pitch.to(device)
            pitchf = pitchf.to(device)
            spec = spec.to(device)
            spec_lengths = spec_lengths.to(device)
            wave = wave.to(device)
            sid = sid.to(device)

            # ─── Determine autocast context ───────────────────────────
            if device_name == "tpu":
                amp_ctx = torch.autocast("xla", dtype=torch.bfloat16)
                noamp_device = "xla"
            elif device_name == "gpu" and use_amp:
                amp_ctx = torch.autocast("cuda", dtype=torch.float16)
                noamp_device = "cuda"
            else:
                amp_ctx = torch.autocast("cpu", enabled=False)
                noamp_device = "cpu"

            with amp_ctx:
                (
                    y_hat, ids_slice, x_mask, z_mask,
                    (z, z_p, m_p, logs_p, m_q, logs_q),
                ) = net_g(phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid)

                mel = spec_to_mel_torch(
                    spec, hps.data.filter_length, hps.data.n_mel_channels,
                    hps.data.sampling_rate, hps.data.mel_fmin, hps.data.mel_fmax,
                )
                y_mel = slice_segments(
                    mel, ids_slice, hps.train.segment_size // hps.data.hop_length
                )

                with torch.autocast(device_type=noamp_device, enabled=False):
                    y_hat_mel = mel_spectrogram_torch(
                        y_hat.float().squeeze(1),
                        hps.data.filter_length, hps.data.n_mel_channels,
                        hps.data.sampling_rate, hps.data.hop_length,
                        hps.data.win_length, hps.data.mel_fmin, hps.data.mel_fmax,
                    )
                if device_name == "tpu":
                    y_hat_mel = y_hat_mel.to(torch.bfloat16)
                elif use_amp and device_name == "gpu":
                    y_hat_mel = y_hat_mel.half()

                wave_sliced = slice_segments(
                    wave, ids_slice * hps.data.hop_length, hps.train.segment_size
                )

                # ─── Discriminator ────────────────────────────────────
                y_d_hat_r, y_d_hat_g, _, _ = net_d(wave_sliced, y_hat.detach())
                with torch.autocast(device_type=noamp_device, enabled=False):
                    loss_disc, losses_disc_r, losses_disc_g = discriminator_loss(
                        y_d_hat_r, y_d_hat_g
                    )

            # Discriminator backward
            optim_d.zero_grad()
            if scaler:
                scaler.scale(loss_disc).backward()
                scaler.unscale_(optim_d)
                clip_grad_value_(net_d.parameters(), None)
                scaler.step(optim_d)
            else:
                loss_disc.backward()
                clip_grad_value_(net_d.parameters(), None)
                optim_d.step()

            # ─── Generator ────────────────────────────────────────
            with amp_ctx:
                y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(wave_sliced, y_hat)
                with torch.autocast(device_type=noamp_device, enabled=False):
                    loss_mel = F.l1_loss(y_mel, y_hat_mel) * hps.train.c_mel
                    loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * hps.train.c_kl
                    loss_fm = feature_loss(fmap_r, fmap_g)
                    loss_gen, losses_gen = generator_loss(y_d_hat_g)
                    loss_gen_all = loss_gen + loss_fm + loss_mel + loss_kl

            # Generator backward
            optim_g.zero_grad()
            if scaler:
                scaler.scale(loss_gen_all).backward()
                scaler.unscale_(optim_g)
                clip_grad_value_(net_g.parameters(), None)
                scaler.step(optim_g)
                scaler.update()
            else:
                loss_gen_all.backward()
                clip_grad_value_(net_g.parameters(), None)
                optim_g.step()

            # TPU sync
            if device_name == "tpu":
                import torch_xla
                torch_xla.sync()

            epoch_loss_g += loss_gen_all.item()
            epoch_loss_d += loss_disc.item()
            n_batches += 1
            global_step += 1

            if global_step % hps.train.log_interval == 0:
                logger.info(
                    f"  Step {global_step} | G: {loss_gen_all.item():.4f} "
                    f"(mel={loss_mel.item():.4f} kl={loss_kl.item():.4f} "
                    f"fm={loss_fm.item():.4f} gen={loss_gen.item():.4f}) | "
                    f"D: {loss_disc.item():.4f}"
                )

        # End of epoch
        scheduler_g.step()
        scheduler_d.step()

        elapsed = time.time() - epoch_start
        avg_g = epoch_loss_g / max(n_batches, 1)
        avg_d = epoch_loss_d / max(n_batches, 1)
        logger.info(
            f"Epoch {epoch}/{start_epoch + epochs - 1} | "
            f"G: {avg_g:.4f} | D: {avg_d:.4f} | "
            f"Time: {elapsed:.1f}s | LR: {scheduler_g.get_last_lr()[0]:.6f}"
        )

        # Save checkpoint
        if epoch % save_freq == 0 or epoch == start_epoch + epochs - 1:
            if device_name == "tpu":
                import torch_xla
                torch_xla.sync()

            save_checkpoint(net_g, net_d, optim_g, optim_d, epoch, checkpoint_dir)
            save_slim_checkpoint(net_g, epoch, hps, checkpoint_dir, sr_key)

    logger.info("Training complete!")
    logger.info(f"Checkpoints saved to: {checkpoint_dir}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 5:
        print("Usage: python train.py <name> <epochs> <target_sr> <save_freq>")
        print("  name: project name (must have preprocessed data in project/<name>/)")
        print("  epochs: number of epochs to train")
        print("  target_sr: 32k, 40k, or 48k")
        print("  save_freq: save checkpoint every N epochs")
        sys.exit(1)

    name = sys.argv[1]
    epochs = int(sys.argv[2])
    sr_key = sys.argv[3]
    save_freq = int(sys.argv[4])

    if sr_key not in ("32k", "40k", "48k"):
        print(f"Invalid sample rate: {sr_key}. Must be 32k, 40k, or 48k.")
        sys.exit(1)

    train(name, epochs, sr_key, save_freq)


if __name__ == "__main__":
    main()
