import multiprocessing
import os
import sys
import traceback
import numpy as np
import librosa
import torch
import json
import soundfile as sf
import time

def get_device():
	"""Get the best available device (TPU > GPU > CPU)"""
	device_name = "cpu"
	
	# Check for TPU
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
	
	# Check for GPU
	if torch.cuda.is_available():
		device = torch.device("cuda:0")
		device_name = "gpu"
		print(f"Using GPU: {torch.cuda.get_device_name(0)}")
		return device, device_name
	
	# Fall back to CPU
	device = torch.device("cpu")
	print("Using CPU")
	return device, device_name

def load_audio(file_path, sr=16000):
	"""Load audio file at specified sample rate"""
	try:
		audio, _ = librosa.load(file_path, sr=sr, mono=True)
		return audio
	except Exception as e:
		print(f"Error loading {file_path}: {e}")
		return None

def extract_f0_crepe(audio, sr=16000, hop_length=160, f0_min=50, f0_max=1100, device=None, device_name="cpu"):
	"""Extract F0 using CREPE with proper device handling"""
	try:
		import torchcrepe
		
		if device is None:
			device, device_name = get_device()
		audio_tensor = torch.from_numpy(audio.copy()).float().unsqueeze(0)
		audio_tensor = audio_tensor.to(device)
		
		model = 'full'
		batch_size = 1024
		if device_name == "cpu":
			model = 'tiny'
			batch_size = 64
		
		print(f"  Using CREPE model '{model}' with batch_size={batch_size} on {device_name}")
		
		f0, pd = torchcrepe.predict(
			audio_tensor,
			sr,
			hop_length,
			f0_min,
			f0_max,
			model,
			batch_size=batch_size,
			device=device,
			return_periodicity=True,
		)
		
		if device_name == "tpu":
			torch_xla.sync()
		
		pd = torchcrepe.filter.median(pd, 3)
		f0 = torchcrepe.filter.mean(f0, 3)
		
		f0[pd < 0.1] = 0
		f0 = f0[0].cpu().numpy()
		
		if len(f0) > 1:
			f0 = f0[1:]
		
		return f0
		
	except ImportError:
		print("TorchCREPE not installed. Using fallback F0 extraction.")
		return extract_f0_fallback(audio, sr, hop_length)
	except Exception as e:
		print(f"Error in CREPE: {e}")
		return extract_f0_fallback(audio, sr, hop_length)

def extract_f0_fallback(audio, sr=16000, hop_length=160):
	"""Fallback F0 extraction using librosa"""
	try:
		# Use librosa's pyin for F0 extraction as fallback
		f0, voiced_flag, voiced_probs = librosa.pyin(
			audio,
			fmin=50,
			fmax=1100,
			sr=sr,
			hop_length=hop_length,
			fill_na=0
		)
		# Replace NaN with 0
		f0 = np.nan_to_num(f0)
		return f0
	except Exception as e:
		print(f"Error in fallback F0: {e}")
		# Last resort: return zeros
		return np.zeros(len(audio) // hop_length)

def coarse_f0(f0, f0_bin=256, f0_min=50.0, f0_max=1100.0):
	"""Convert F0 to coarse F0 representation"""
	f0_mel_min = 1127 * np.log(1 + f0_min / 700)
	f0_mel_max = 1127 * np.log(1 + f0_max / 700)
	
	f0_mel = 1127 * np.log(1 + f0 / 700)
	f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * (f0_bin - 2) / (f0_mel_max - f0_mel_min) + 1
	
	f0_mel[f0_mel <= 1] = 1
	f0_mel[f0_mel > f0_bin - 1] = f0_bin - 1
	f0_coarse = np.rint(f0_mel).astype(int)
	
	return f0_coarse

def extract_features_hubert(audio_path, device=None, device_name="cpu", feature_dim=768):
	"""Extract features using HuBERT model (preferred method for RVC v2)"""
	try:
		from transformers import HubertModel
		import soundfile as sf

		if device is None:
			device, device_name = get_device()

		# Load audio at 16kHz
		audio, sr = sf.read(audio_path)
		if sr != 16000:
			audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
			sr = 16000
		if len(audio.shape) > 1:
			audio = audio.mean(axis=-1)

		# Load HuBERT model
		model_path = os.path.join("models", "pretrained_v2", "hubert_base.pt")
		if os.path.exists(model_path):
			# Load local checkpoint
			import fairseq
			models, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task([model_path])
			model = models[0].to(device)
			model.eval()

			audio_tensor = torch.from_numpy(audio).float().unsqueeze(0).to(device)
			with torch.no_grad():
				features = model.extract_features(audio_tensor)[0]
				if device_name == "tpu":
					import torch_xla
					torch_xla.sync()
				features = features.squeeze(0).cpu().numpy()
		else:
			# Fall back to HuggingFace transformers
			model = HubertModel.from_pretrained("facebook/hubert-base-ls960").to(device)
			model.eval()

			audio_tensor = torch.from_numpy(audio).float().unsqueeze(0).to(device)
			with torch.no_grad():
				outputs = model(audio_tensor)
				if device_name == "tpu":
					import torch_xla
					torch_xla.sync()
				features = outputs.last_hidden_state.squeeze(0).cpu().numpy()

		# HuBERT base outputs 768-dim features — matches our feature_dim
		if features.shape[1] != feature_dim:
			# Pad or truncate feature dimension
			if features.shape[1] < feature_dim:
				repeats = feature_dim // features.shape[1] + 1
				features = np.tile(features, (1, repeats))[:, :feature_dim]
			else:
				features = features[:, :feature_dim]

		return features.astype(np.float32)

	except ImportError:
		print("HuBERT not available (install transformers or fairseq). Using mel-spectrogram fallback.")
		return None
	except Exception as e:
		print(f"HuBERT extraction failed: {e}. Using mel-spectrogram fallback.")
		return None


def extract_features_simple(audio_path, feature_dim=768):
	"""Simple feature extraction using mel spectrograms"""
	try:
		# Load audio at 16kHz
		audio, sr = sf.read(audio_path)
		if sr != 16000:
			audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
			sr = 16000
		
		# Ensure mono
		if len(audio.shape) > 1:
			audio = audio.mean(axis=-1)
		
		# Extract various features
		hop_length = 320  # ~20ms at 16kHz
		
		# 1. Mel spectrogram
		mel = librosa.feature.melspectrogram(
			y=audio, sr=sr, n_mels=128, hop_length=hop_length, n_fft=1024
		)
		mel_db = librosa.power_to_db(mel, ref=np.max)
		
		# 2. MFCC
		mfcc = librosa.feature.mfcc(
			y=audio, sr=sr, n_mfcc=40, hop_length=hop_length
		)
		
		# 3. Spectral features
		spectral_centroid = librosa.feature.spectral_centroid(
			y=audio, sr=sr, hop_length=hop_length
		)
		spectral_rolloff = librosa.feature.spectral_rolloff(
			y=audio, sr=sr, hop_length=hop_length
		)
		
		# 4. Zero crossing rate
		zcr = librosa.feature.zero_crossing_rate(
			audio, frame_length=1024, hop_length=hop_length
		)
		
		# Combine features
		features = np.vstack([
			mel_db,  # 128
			mfcc,	# 40
			spectral_centroid,  # 1
			spectral_rolloff,   # 1
			zcr	  # 1
		])  # Total: 171
		
		# Transpose to (time, features)
		features = features.T
		
		# Pad or truncate to desired dimension
		current_dim = features.shape[1]
		if current_dim < feature_dim:
			# Repeat features to reach desired dimension
			repeats = feature_dim // current_dim + 1
			features = np.tile(features, (1, repeats))[:, :feature_dim]
		else:
			features = features[:, :feature_dim]
		
		# Normalize
		features = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-7)
		
		return features.astype(np.float32)
		
	except Exception as e:
		print(f"Error in feature extraction: {e}")
		return None

def process_file_sequential(file_path, file_name, output_dirs, f0_method, device, device_name):
	"""Process a single file (for sequential processing with shared device)"""
	f0_dir, f0nsf_dir, feature_dir = output_dirs
	
	try:
		# Check if outputs already exist
		f0_path = os.path.join(f0_dir, file_name + ".npy")
		f0nsf_path = os.path.join(f0nsf_dir, file_name + ".npy")
		feature_path = os.path.join(feature_dir, file_name + ".npy")
		
		# Load audio for F0 extraction
		if not os.path.exists(f0_path) or not os.path.exists(f0nsf_path):
			audio = load_audio(file_path, sr=16000)
			if audio is None:
				return f"Failed to load {file_name}"
			
			# Extract F0
			if f0_method == "crepe":
				f0 = extract_f0_crepe(audio, device=device, device_name=device_name)
			elif f0_method == "pyin":
				f0 = extract_f0_fallback(audio)
			else:  # zero
				f0 = np.zeros(len(audio) // 160)
			
			# Save F0 files
			np.save(f0nsf_path, f0, allow_pickle=False)
			np.save(f0_path, coarse_f0(f0), allow_pickle=False)
		
		# Extract features if not exists (try HuBERT first, fall back to mel-spectrogram)
		if not os.path.exists(feature_path):
			features = extract_features_hubert(file_path, device, device_name)
			if features is None:
				features = extract_features_simple(file_path)
			if features is not None:
				np.save(feature_path, features, allow_pickle=False)
			else:
				return f"Failed to extract features for {file_name}"
		
		return f"Processed {file_name}"
		
	except Exception as e:
		return f"Error processing {file_name}: {str(e)}"

def process_file_parallel(args):
	"""Process a single file (for multiprocessing)"""
	file_path, file_name, output_dirs, f0_method = args
	return process_file_sequential(file_path, file_name, output_dirs, f0_method, None, "cpu")

def create_index_file(feature_dir, output_path):
	"""Create feature index"""
	all_features = []
	file_info = []
	
	for file_name in sorted(os.listdir(feature_dir)):
		if file_name.endswith('.npy'):
			feature_path = os.path.join(feature_dir, file_name)
			features = np.load(feature_path)
			all_features.append(features)
			file_info.append({
				'name': file_name,
				'shape': features.shape,
				'start_idx': len(all_features) - 1
			})
	
	if all_features:
		# Stack all features
		all_features = np.vstack(all_features)
		
		# Save concatenated features
		np.save(output_path, all_features, allow_pickle=False)
		
		return all_features.shape, file_info
	
	return None, []

def main():
	if len(sys.argv) < 2:
		print("Usage: python extract.py <name> [f0_method] [n_processes]")
		print("  f0_method: 'crepe', 'pyin', or 'zero' (default: crepe)")
		print("  n_processes: number of processes (default: 1 for GPU/TPU, CPU count for CPU)")
		sys.exit(1)
	
	name = sys.argv[1]
	f0_method = sys.argv[2] if len(sys.argv) > 2 else "crepe"
	
	# Get device first to determine default process count
	device, device_name = get_device()
	
	# Default to 1 process for GPU/TPU (to avoid device conflicts), CPU count for CPU
	default_processes = 1 if device_name in ["gpu", "tpu"] else multiprocessing.cpu_count()
	n_processes = int(sys.argv[3]) if len(sys.argv) > 3 else default_processes
	
	# Force single process for GPU/TPU
	if device_name in ["gpu", "tpu"] and n_processes > 1:
		print(f"Forcing single process for {device_name.upper()}")
		n_processes = 1
	
	# Setup directories
	project_dir = os.path.join("project", name)
	preprocess_dir = os.path.join(project_dir, "preprocess")
	input_dir = os.path.join(preprocess_dir, "1_16k_wavs")
	
	if not os.path.exists(input_dir):
		print(f"Input directory not found: {input_dir}")
		print("Please run preprocess.py first")
		sys.exit(1)
	
	# Create output directories
	f0_dir = os.path.join(preprocess_dir, "2a_f0")
	f0nsf_dir = os.path.join(preprocess_dir, "2b-f0nsf")
	feature_dir = os.path.join(preprocess_dir, "3_feature768")
	
	os.makedirs(f0_dir, exist_ok=True)
	os.makedirs(f0nsf_dir, exist_ok=True)
	os.makedirs(feature_dir, exist_ok=True)
	
	# Get all wav files
	wav_files = [f for f in os.listdir(input_dir) if f.endswith('.wav')]
	
	if not wav_files:
		print(f"No wav files found in {input_dir}")
		sys.exit(1)
	
	print(f"\nExtracting features for {name}")
	print(f"Found {len(wav_files)} files")
	print(f"F0 method: {f0_method}")
	print(f"Device: {device_name.upper()}")
	print(f"Processes: {n_processes}")
	
	# Create log file
	log_path = os.path.join(preprocess_dir, "extract_f0_feature.log")
	with open(log_path, 'w') as log:
		log.write(f"Feature extraction for {name}\n")
		log.write(f"Files: {len(wav_files)}\n")
		log.write(f"F0 method: {f0_method}\n")
		log.write(f"Device: {device_name}\n\n")
	
	# Process files
	print("\nProcessing files...")
	start_time = time.time()
	
	output_dirs = (f0_dir, f0nsf_dir, feature_dir)
	
	if n_processes == 1 or device_name in ["gpu", "tpu"]:
		# Sequential processing for GPU/TPU
		results = []
		for i, wav_file in enumerate(wav_files):
			if i % 10 ==0 and i > 0:
				elapsed = time.time() - start_time
				rate = i / elapsed
				remaining = (len(wav_files) - i) / rate
				print(f"Progress: {i}/{len(wav_files)} files, {elapsed:.1f}s elapsed, ~{remaining:.1f}s remaining")
			
			file_path = os.path.join(input_dir, wav_file)
			file_name = os.path.splitext(wav_file)[0]
			result = process_file_sequential(file_path, file_name, output_dirs, f0_method, device, device_name)
			results.append(result)
			
			# Sync TPU periodically
			if device_name == "tpu" and i % 10 == 0:
				import torch_xla
				torch_xla.sync()
	else:
		# Parallel processing for CPU
		process_args = [
			(
				os.path.join(input_dir, wav_file),
				os.path.splitext(wav_file)[0],
				output_dirs,
				f0_method
			)
			for wav_file in wav_files
		]
		
		with multiprocessing.Pool(n_processes) as pool:
			results = pool.map(process_file_parallel, process_args)
	
	elapsed = time.time() - start_time
	print(f"\nProcessing completed in {elapsed:.1f} seconds")
	
	# Log results
	with open(log_path, 'a') as log:
		for result in results:
			log.write(result + '\n')
	
	# Print summary
	success_count = sum(1 for r in results if "Processed" in r)
	fail_count = len(results) - success_count
	print(f"Successfully processed: {success_count}/{len(results)} files")
	if fail_count > 0:
		print(f"Failed: {fail_count} files (check log for details)")
	
	# Create index
	print("\nCreating feature index...")
	index_path = os.path.join(project_dir, "total_fea.npy")
	shape, file_info = create_index_file(feature_dir, index_path)
	
	if shape:
		print(f"Feature index created: {shape}")
		
		# Save index metadata
		index_meta = {
			"shape": shape,
			"n_files": len(file_info),
			"feature_dim": 768,
			"files": file_info[:10]  # Save only first 10 for readability
		}
		
		with open(os.path.join(project_dir, "feature.index"), 'w') as f:
			json.dump(index_meta, f, indent=2)
	
	# Create config
	config = {
		"name": name,
		"version": "v2",
		"sample_rate": 16000,
		"hop_length": 160,
		"f0_method": f0_method,
		"feature_dim": 768,
		"f0_min": 50,
		"f0_max": 1100,
		"f0_bin": 256,
		"device_used": device_name,
		"processing_time": elapsed
	}
	
	with open(os.path.join(project_dir, "config.json"), 'w') as f:
		json.dump(config, f, indent=2)
	
	print(f"\nExtraction complete!")
	print(f"Output directory: {project_dir}")
	print(f"Log file: {log_path}")

if __name__ == "__main__":
	main()