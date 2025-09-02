

# 🧠 Diffusion-Ready VAE for Scanned Document Reconstruction

This project implements a **Variational Autoencoder (VAE)** trained on scanned document images (FUNSD dataset) to compress, reconstruct, and prepare for **diffusion-based super-resolution**. The aim is to enhance noisy or low-quality scanned documents for downstream tasks like OCR.

---

## 📌 Overview

- ✅ Train a VAE on the **FUNSD** scanned document dataset.
- ✅ Encode 512×512 grayscale images into a low-dimensional **latent space**.
- ✅ Learn to reconstruct the documents from latent vectors.
- 🔜 Future: Train a **latent diffusion model** on the encoded space to enhance fine details.
- 🔤 Optional: Add OCR decoding on top (e.g., TrOCR or Tesseract) for real-world evaluation.

---

## 🏗️ Architecture

[ Scanned Image ]

↓

VAE Encoder (CNN)

↓

Latent Vector (z)

↓

VAE Decoder (CNN)

↓

[ Reconstructed Image ]

The latent space will later be enhanced with a diffusion model (e.g., DDPM or DDIM) to recover fine-grained text.

---

## 📂 Dataset

- **FUNSD** – Form Understanding in Noisy Scanned Documents  
  Loaded via HuggingFace 🤗 datasets API.

> 📎 Each image is a scanned form (document) with layout and printed/handwritten text.

```python
from datasets import load_dataset
dataset = load_dataset("nielsr/funsd", split="train")


⸻

🔧 Setup

# 1. Create virtual environment (optional)
python -m venv vae_env
source vae_env/bin/activate  # Linux/macOS
# .\vae_env\Scripts\activate  # Windows

# 2. Install dependencies
pip install torch torchvision datasets matplotlib


⸻

🚀 Training the VAE

# Python script (coming soon as train_vae.py)

# Step-by-step notebook:
# notebooks/train_vae_funsd.ipynb

	•	Latent dimension: 128
	•	Image resolution: 512x512
	•	Loss: MSE + KL divergence
	•	Optimizer: Adam (lr=1e-4)
	•	Epochs: 10–50 recommended

⸻

🔮 Coming Next
	•	Latent Diffusion Model (LDM) over VAE latent space
	•	OCR pipeline for performance benchmarking
	•	Noise injection + denoising via diffusion



⸻

✍️ Author

Neeraj Bhardwaj
📚 MSc Artificial Intelligence – Nottingham Trent University
🔬 AI Research Intern | DeepCognition 

⸻

📄 License

MIT License – feel free to use, adapt, and extend.

⸻

🙌 Acknowledgements
	•	Hugging Face Datasets
	•	FUNSD Dataset
	•	Original Latent Diffusion Paper (2022)

---

