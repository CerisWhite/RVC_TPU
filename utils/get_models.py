"""
get_models.py - Download all necessary models for singing voice conversion
"""

import os
from pathlib import Path
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
pretrained_dir = MODELS_DIR / "pretrained"
pretrained_v2_dir = MODELS_DIR / "pretrained_v2"

RVC_DOWNLOAD_LINK = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/"

def dl_model(link, model_name, dir_name):
	with requests.get(f"{link}{model_name}") as r:
		r.raise_for_status()
		os.makedirs(os.path.dirname(dir_name / model_name), exist_ok=True)
		with open(dir_name / model_name, "wb") as f:
			for chunk in r.iter_content(chunk_size=8192):
				f.write(chunk)

def main():
	print("\nDownloading HuBERT base...")
	dl_model(RVC_DOWNLOAD_LINK, "hubert_base.pt", MODELS_DIR / "hubert")	
	model_names = [
		"D32k.pth",
		"D40k.pth",
		"D48k.pth",
		"G32k.pth",
		"G40k.pth",
		"G48k.pth",
		"f0D32k.pth",
		"f0D40k.pth",
		"f0D48k.pth",
		"f0G32k.pth",
		"f0G40k.pth",
		"f0G48k.pth",
	]
	for model in model_names:
		print(f"Downloading pretrain {model}...")
		dl_model(RVC_DOWNLOAD_LINK + "pretrained/", model, pretrained_dir)
		dl_model(RVC_DOWNLOAD_LINK + "pretrained_v2/", model, pretrained_v2_dir)

if __name__ == "__main__":
	main()