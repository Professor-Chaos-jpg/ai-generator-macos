#!/bin/bash
# AI Generator - One-time setup script
# Run this once after cloning the repository

set -e

echo "🤖 AI Generator for macOS - Setup"
echo "=================================="

# Check macOS version
MACOS_VERSION=$(sw_vers -productVersion)
echo "macOS Version: $MACOS_VERSION"

# Check for Apple Silicon
ARCH=$(uname -m)
if [[ "$ARCH" != "arm64" ]]; then
    echo "⚠️  Warning: This app is optimized for Apple Silicon (M1/M2/M3/M4)"
    echo "    You're running on $ARCH. Performance may vary."
fi

# Check for Homebrew
if ! command -v brew &> /dev/null; then
    echo "📦 Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
fi

# Install Python if not present
if ! command -v python3 &> /dev/null; then
    echo "🐍 Installing Python..."
    brew install python@3.11
fi

# Install python-tk for GUI support
echo "🔧 Installing tkinter support..."
brew install python-tk@3.11 2>/dev/null || brew install python-tk

# Create virtual environment
echo "📁 Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# Install PyTorch with MPS support
echo "🔥 Installing PyTorch (MPS-enabled)..."
pip install torch torchvision torchaudio

# Install diffusion libraries
echo "🎨 Installing diffusers & transformers..."
pip install diffusers transformers accelerate safetensors huggingface_hub

# Install Pillow for image handling
pip install pillow

echo ""
echo "✅ Setup complete!"
echo ""
echo "To run the app:"
echo "  ./run_app.sh"
echo ""
echo "Or open the macOS app bundle:"
echo "  open AI_Generator.app"
echo ""
echo "Next steps:"
echo "  1. Run ./run_app.sh"
echo "  2. Click '➕ Download Model'"
echo "  3. Select 'Stable Diffusion 1.5' (recommended for 16GB RAM)"
echo "  4. Click Download, then select the model and click 'Generate'"