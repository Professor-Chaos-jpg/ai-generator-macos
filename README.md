# 🤖 AI image generator for macOS
  -Runs hugging face models localy

A native macOS application for running local AI image and video generation models on Apple Silicon (M1/M2/M3/M4). Built with Python, Tkinter, and Hugging Face `diffusers` — optimized for MPS (Metal Performance Shaders) acceleration.

![macOS](https://img.shields.io/badge/macOS-11%2B-blue)
![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M1%2FM2%2FM3%2FM4-green)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## ✨ Features

- **📁 Model Management** — Browse local models, select custom folders, auto-detect model types (SD 1.5, SDXL, Flux)
- **⬇️ One-Click Downloads** — Download models directly from Hugging Face Hub with progress tracking
- **🎨 Text-to-Image** — Generate images with Stable Diffusion, SDXL, Flux (with MPS acceleration)
- **🎬 Text-to-Video** — Experimental video generation (frame-by-frame + GIF/MP4 export)
- **💾 Save & Export** — Save images as PNG/JPEG, videos as MP4 or GIF
- **⚡ MPS Optimized** — Native Apple Silicon GPU acceleration via PyTorch MPS
- **🖥️ Native macOS UI** — Clean Tkinter interface that feels at home on macOS

---

## 🚀 Quick Start

### Prerequisites
- macOS 11+ (Big Sur or later)
- Apple Silicon Mac (M1/M2/M3/M4)
- 16GB+ RAM recommended (8GB works for smaller models)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ai-generator-macos.git
cd ai-generator-macos

# Run the setup script (creates venv, installs dependencies)
./setup.sh

# Launch the app
./run_app.sh
```

Or open the macOS app bundle directly:
```bash
open AI_Generator.app
```

---

## 📦 Recommended Models

| Model | Type | Size | Best For |
|-------|------|------|----------|
| `runwayml/stable-diffusion-v1-5` | SD 1.5 | ~4 GB | General purpose, fast |
| `stabilityai/sdxl-turbo` | SDXL Turbo | ~3 GB | Ultra-fast (1-4 steps) |
| `stabilityai/stable-diffusion-xl-base-1.0` | SDXL | ~7 GB | High quality |
| `black-forest-labs/FLUX.1-schnell` | Flux | ~24 GB | **Best quality** (needs 24GB+ RAM) |
| `stabilityai/stable-video-diffusion-img2vid-xt` | SVD | ~5 GB | Image-to-video |

> ⚠️ **RAM Note**: On 16GB Macs, stick to SD 1.5, SDXL Turbo, or quantized models. Flux and SDXL Base may cause memory pressure.

---

## 🛠️ Manual Setup (Alternative)

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install PyTorch with MPS support
pip install torch torchvision torchaudio

# Install diffusion libraries
pip install diffusers transformers accelerate safetensors huggingface_hub

# Run
python3 ai_app.py
```

---

## 📁 Project Structure

```
ai-generator-macos/
├── ai_app.py              # Main application
├── run_app.sh             # Launcher script
├── setup.sh               # One-time setup script
├── AI_Generator.app/      # macOS app bundle
├── models/                # Model storage (gitignored)
├── outputs/               # Generated images/videos (gitignored)
├── venv/                  # Python virtual environment (gitignored)
├── .gitignore
└── README.md
```

---

## 🎯 Usage

1. **Launch** the app via `./run_app.sh` or `AI_Generator.app`
2. **Download a model** — Click "➕ Download Model", pick from recommendations or enter a custom Hugging Face repo ID
3. **Select model** — Click on a model in the list to load it (shows progress)
4. **Generate** — Enter a prompt, adjust parameters, click "🎨 Generate Image"
5. **Save** — Use "💾 Save Image" or "💾 Save Video/GIF" to export results

---

## ⌨️ Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `⌘+N` | New generation (focus prompt) |
| `⌘+S` | Save current image |
| `⌘+R` | Refresh model list |
| `Esc` | Cancel generation |

---

## 🔧 Configuration

Settings are stored in `config.json`:
```json
{
  "model_folder": "~/Documents/AI_Models",
  "output_folder": "~/Pictures/AI_Generated",
  "last_model": "models/stable-diffusion-v1-5",
  "theme": "system"
}
```

---

## 🤝 Contributing

PRs welcome! Please:
1. Fork the repo
2. Create a feature branch
3. Make your changes
4. Submit a PR with a clear description

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👥 Authors

- **Claude Code** — Architecture, implementation, UI/UX
- **AI Assistant** — Co-author, testing, optimization

---

## 🙏 Acknowledgments

- [Hugging Face](https://huggingface.co) — Models & `diffusers` library
- [PyTorch](https://pytorch.org) — MPS acceleration on Apple Silicon
- [Stability AI](https://stability.ai) — Stable Diffusion models
- [Black Forest Labs](https://blackforestlabs.ai) — Flux models
