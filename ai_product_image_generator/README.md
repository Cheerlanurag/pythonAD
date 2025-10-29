# AI Product Image Generator

Generate product mockups from a name and description using Stable Diffusion + Gradio.

## Features
- Prompt builder (name + description + style presets)
- Multiple images per prompt, seed for reproducibility
- Adjustable steps and guidance scale
- Runs on CPU or GPU (GPU recommended)

## Setup
1. (Optional) Create & activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r ai_product_image_generator/requirements.txt
   ```
3. (If prompted) Accept the license and login to Hugging Face for the chosen model:
   ```bash
   huggingface-cli login
   ```

Notes:
- First run downloads ~2–4 GB of model weights. Set `HF_HOME` to a drive with space if needed.
- For NVIDIA GPU acceleration, install the CUDA build of PyTorch that matches your driver/CUDA from https://pytorch.org/get-started/locally/
   - Example (CUDA 12.x):
      ```powershell
      # PowerShell
      pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio
      ```
   - If you prefer CPU only:
      ```powershell
      pip install torch --index-url https://download.pytorch.org/whl/cpu
      ```
   - Verify GPU:
      ```powershell
      python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
      ```

## Run
```bash
python ai_product_image_generator/app.py
```
Open http://localhost:7860 in your browser.

## Troubleshooting
- Auth/license error: Visit the model page on Hugging Face, accept terms, then `huggingface-cli login`.
- Slow generation on CPU: Lower steps to ~15 and images to 1; consider using a GPU.
- Out of memory: Reduce steps, use 512x512 default, or close other GPU apps.
 - Using AUTOMATIC1111 already? This app is standalone and can coexist; it downloads models via diffusers to your HF cache.
