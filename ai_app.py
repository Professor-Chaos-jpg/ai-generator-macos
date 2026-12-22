#!/usr/bin/env python3
"""
🤖 AI Image & Video Generator for macOS (Apple Silicon M1/M2/M3/M4)
Text-to-Image and Text-to-Video using MPS acceleration.

Features:
- Model folder selection & auto-discovery
- Download models from Hugging Face
- Text-to-Image (Stable Diffusion, SDXL, Flux)
- Text-to-Video (AnimateDiff-style, SVD)
- Save generated images/videos
- MPS (Metal Performance Shaders) acceleration
"""

import os
import sys
import json
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk
from typing import Optional, List, Dict, Any

# ============================================================================
# DEPENDENCY CHECK
# ============================================================================
try:
    import torch
    import torch.backends.mps
    HAS_TORCH = True
    MPS_AVAILABLE = torch.backends.mps.is_available()
except ImportError:
    HAS_TORCH = False
    MPS_AVAILABLE = False

try:
    from diffusers import (
        StableDiffusionPipeline,
        StableDiffusionXLPipeline,
        StableDiffusionImg2ImgPipeline,
        DiffusionPipeline,
    )
    from diffusers.utils import load_image
    HAS_DIFFUSERS = True
except ImportError:
    HAS_DIFFUSERS = False

try:
    from huggingface_hub import hf_hub_download, list_repo_files, HfApi
    HAS_HF_HUB = True
except ImportError:
    HAS_HF_HUB = False


# ============================================================================
# CONSTANTS & CONFIG
# ============================================================================
CONFIG_FILE = Path(__file__).parent / "config.json"
DEFAULT_MODELS_DIR = Path(__file__).parent / "models"
DEFAULT_OUTPUT_DIR = Path(__file__).parent / "outputs"

# Popular model suggestions for easy download
RECOMMENDED_MODELS = {
    "Stable Diffusion 1.5": {
        "repo_id": "runwayml/stable-diffusion-v1-5",
        "type": "sd15",
        "size_gb": 4,
        "description": "Classic SD 1.5 - good quality, fast"
    },
    "Stable Diffusion XL Base": {
        "repo_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "type": "sdxl",
        "size_gb": 7,
        "description": "SDXL Base - high quality, needs more VRAM"
    },
    "SDXL Turbo (Fast)": {
        "repo_id": "stabilityai/sdxl-turbo",
        "type": "sdxl_turbo",
        "size_gb": 3,
        "description": "SDXL Turbo - 1-4 steps, very fast"
    },
    "Flux Schnell (Fast)": {
        "repo_id": "black-forest-labs/FLUX.1-schnell",
        "type": "flux",
        "size_gb": 24,
        "description": "Flux Schnell - excellent quality, 4 steps, NEEDS 24GB+ RAM"
    },
    "Flux Dev": {
        "repo_id": "black-forest-labs/FLUX.1-dev",
        "type": "flux",
        "size_gb": 24,
        "description": "Flux Dev - best quality, 20-50 steps, NEEDS 24GB+ RAM"
    },
    "AnimateDiff SD 1.5": {
        "repo_id": "guoyww/animatediff",
        "type": "animatediff",
        "size_gb": 1,
        "description": "Motion module for video (needs SD 1.5 base)"
    },
    "Stable Video Diffusion (SVD)": {
        "repo_id": "stabilityai/stable-video-diffusion-img2vid-xt",
        "type": "svd",
        "size_gb": 5,
        "description": "Image-to-video, 25 frames, needs ~12GB"
    },
}

DEVICE = "mps" if MPS_AVAILABLE else "cpu"
DTYPE = torch.float16 if MPS_AVAILABLE else torch.float32


# ============================================================================
# CONFIG HELPER
# ============================================================================
def load_config() -> Dict[str, Any]:
    """Load application configuration."""
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "model_folder": str(DEFAULT_MODELS_DIR),
        "output_folder": str(DEFAULT_OUTPUT_DIR),
        "last_model": None,
        "theme": "system"
    }


def save_config(config: Dict[str, Any]) -> None:
    """Save application configuration."""
    try:
        with open(CONFIG_FILE, "w") as f:
            json.dump(config, f, indent=2)
    except Exception as e:
        print(f"Config save error: {e}")


# ============================================================================
# MODEL MANAGER
# ============================================================================
class ModelManager:
    """Handles model discovery, loading, and downloading."""

    def __init__(self, models_dir: Path):
        self.models_dir = models_dir
        self.models_dir.mkdir(exist_ok=True, parents=True)
        self.current_pipeline = None
        self.current_model_info = None
        self._discovered_models: List[Dict[str, Any]] = []

    def discover_models(self) -> List[Dict[str, Any]]:
        """Scan models folder for available models."""
        models = []

        if not self.models_dir.exists():
            return models

        for item in self.models_dir.iterdir():
            if item.is_dir():
                # Check for diffusers model (config.json)
                config_path = item / "config.json"
                if config_path.exists():
                    model_type = self._detect_model_type(item)
                    models.append({
                        "name": item.name,
                        "path": str(item),
                        "type": model_type,
                        "is_local": True,
                        "size_mb": self._get_dir_size_mb(item),
                    })
            elif item.suffix in [".safetensors", ".ckpt", ".pt", ".bin"]:
                model_type = self._detect_type_from_filename(item.name)
                models.append({
                    "name": item.name,
                    "path": str(item),
                    "type": model_type,
                    "is_local": True,
                    "size_mb": item.stat().st_size / (1024 * 1024),
                })

        self._discovered_models = models
        return models

    def _detect_model_type(self, model_path: Path) -> str:
        """Detect model type from config.json."""
        try:
            with open(model_path / "config.json", "r") as f:
                config = json.load(f)

            # Check model architecture
            arch = config.get("_class_name", "").lower()
            if "flux" in arch:
                return "flux"
            elif "sdxl" in arch or "stable-diffusion-xl" in arch:
                return "sdxl"
            elif "stable-diffusion" in arch or "unet" in str(config).lower():
                # Could be SD 1.5 or SDXL - check more
                if config.get("cross_attention_dim", 768) == 2048:
                    return "sdxl"
                return "sd15"
            return "unknown"
        except Exception:
            return "unknown"

    def _detect_type_from_filename(self, filename: str) -> str:
        """Guess model type from filename."""
        fn = filename.lower()
        if "flux" in fn:
            return "flux"
        if "sdxl" in fn or "xl" in fn:
            return "sdxl"
        if "sd15" in fn or "v1-5" in fn or "v1_5" in fn:
            return "sd15"
        return "unknown"

    def _get_dir_size_mb(self, path: Path) -> float:
        """Get directory size in MB."""
        try:
            total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
            return total / (1024 * 1024)
        except Exception:
            return 0

    def load_model(self, model_info: Dict[str, Any], progress_callback=None) -> bool:
        """Load a model into the pipeline."""
        try:
            model_path = model_info["path"]
            model_type = model_info["type"]

            if progress_callback:
                progress_callback(0, f"Loading {model_info['name']}...")

            # Clear previous pipeline
            if self.current_pipeline:
                del self.current_pipeline
                if MPS_AVAILABLE:
                    torch.mps.empty_cache()

            # Load based on type
            if model_type == "flux":
                self.current_pipeline = self._load_flux(model_path, progress_callback)
            elif model_type == "sdxl":
                self.current_pipeline = self._load_sdxl(model_path, progress_callback)
            elif model_type == "sd15":
                self.current_pipeline = self._load_sd15(model_path, progress_callback)
            else:
                # Try auto-detect with DiffusionPipeline
                if progress_callback:
                    progress_callback(50, "Auto-detecting model type...")
                self.current_pipeline = DiffusionPipeline.from_pretrained(
                    model_path,
                    torch_dtype=DTYPE,
                    variant="fp16" if MPS_AVAILABLE else None,
                    use_safetensors=True,
                )
                self.current_pipeline = self.current_pipeline.to(DEVICE)

            if progress_callback:
                progress_callback(100, "Model loaded successfully!")

            self.current_model_info = model_info
            return True

        except Exception as e:
            print(f"Load error: {e}")
            if progress_callback:
                progress_callback(100, f"Error: {e}")
            self.current_pipeline = None
            return False

    def _load_sd15(self, path: str, progress_callback=None) -> Any:
        """Load Stable Diffusion 1.5 pipeline."""
        pipe = StableDiffusionPipeline.from_pretrained(
            path,
            torch_dtype=DTYPE,
            variant="fp16" if MPS_AVAILABLE else None,
            use_safetensors=True,
        )
        return pipe.to(DEVICE)

    def _load_sdxl(self, path: str, progress_callback=None) -> Any:
        """Load SDXL pipeline."""
        pipe = StableDiffusionXLPipeline.from_pretrained(
            path,
            torch_dtype=DTYPE,
            variant="fp16" if MPS_AVAILABLE else None,
            use_safetensors=True,
        )
        return pipe.to(DEVICE)

    def _load_flux(self, path: str, progress_callback=None) -> Any:
        """Load Flux pipeline."""
        pipe = DiffusionPipeline.from_pretrained(
            path,
            torch_dtype=DTYPE,
            variant="fp16" if MPS_AVAILABLE else None,
            use_safetensors=True,
        )
        return pipe.to(DEVICE)

    def download_model(self, repo_id: str, local_name: str, progress_callback=None) -> Optional[Dict[str, Any]]:
        """Download a model from Hugging Face Hub."""
        if not HAS_HF_HUB:
            raise RuntimeError("huggingface_hub not installed")

        target_path = self.models_dir / local_name

        try:
            if progress_callback:
                progress_callback(0, f"Starting download: {repo_id}")

            # Create directory
            target_path.mkdir(parents=True, exist_ok=True)

            # Download using huggingface_hub
            from huggingface_hub import snapshot_download

            def progress_bar(current, total):
                if progress_callback and total > 0:
                    pct = int((current / total) * 100)
                    progress_callback(pct, f"Downloading... {pct}%")

            snapshot_download(
                repo_id=repo_id,
                local_dir=target_path,
                local_dir_use_symlinks=False,
                resume_download=True,
            )

            if progress_callback:
                progress_callback(100, "Download complete!")

            # Detect type and return model info
            model_type = self._detect_model_type(target_path)
            return {
                "name": local_name,
                "path": str(target_path),
                "type": model_type,
                "is_local": True,
                "size_mb": self._get_dir_size_mb(target_path),
            }

        except Exception as e:
            if progress_callback:
                progress_callback(100, f"Error: {e}")
            # Cleanup on failure
            import shutil
            if target_path.exists():
                shutil.rmtree(target_path, ignore_errors=True)
            raise


# ============================================================================
# GENERATION ENGINE
# ============================================================================
class GenerationEngine:
    """Handles image and video generation."""

    def __init__(self, model_manager: ModelManager, output_dir: Path):
        self.model_manager = model_manager
        self.output_dir = output_dir
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.last_image = None
        self.last_video_frames = None

    def generate_image(
        self,
        prompt: str,
        negative_prompt: str = "",
        steps: int = 20,
        guidance: float = 7.0,
        width: int = 512,
        height: int = 512,
        seed: int = -1,
        progress_callback=None,
    ) -> Any:
        """Generate an image from text prompt."""
        pipe = self.model_manager.current_pipeline
        if not pipe:
            raise RuntimeError("No model loaded")

        if progress_callback:
            progress_callback(10, "Preparing generation...")

        # Set seed
        generator = None
        if seed >= 0:
            generator = torch.Generator(device=DEVICE).manual_seed(seed)

        # Get model type for parameter adjustments
        model_type = self.model_manager.current_model_info.get("type", "unknown") if self.model_manager.current_model_info else "unknown"

        # Adjust parameters for model type
        if model_type == "sdxl_turbo":
            steps = min(steps, 4)
            guidance = 0.0  # Turbo doesn't use guidance
        elif model_type == "flux":
            # Flux handles things differently
            pass

        if progress_callback:
            progress_callback(20, f"Generating ({steps} steps)...")

        # Generate
        with torch.autocast(DEVICE, dtype=DTYPE):
            result = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt if negative_prompt else None,
                num_inference_steps=steps,
                guidance_scale=guidance,
                width=width,
                height=height,
                generator=generator,
            )

        if progress_callback:
            progress_callback(90, "Processing result...")

        image = result.images[0]
        self.last_image = image

        if progress_callback:
            progress_callback(100, "Done!")

        return image

    def generate_video(
        self,
        prompt: str,
        negative_prompt: str = "",
        steps: int = 20,
        guidance: float = 7.0,
        num_frames: int = 16,
        fps: int = 8,
        width: int = 512,
        height: int = 512,
        seed: int = -1,
        progress_callback=None,
    ) -> List[Any]:
        """Generate video frames (simplified - generates multiple images)."""
        # For now, generate multiple frames with slight variations
        # Real video diffusion would need SVD or AnimateDiff pipeline
        pipe = self.model_manager.current_pipeline
        if not pipe:
            raise RuntimeError("No model loaded")

        frames = []
        generator = None
        if seed >= 0:
            generator = torch.Generator(device=DEVICE).manual_seed(seed)

        for i in range(num_frames):
            if progress_callback:
                progress_callback(int((i / num_frames) * 90), f"Generating frame {i+1}/{num_frames}")

            # Vary seed slightly for each frame
            if generator:
                frame_generator = torch.Generator(device=DEVICE).manual_seed(seed + i)
            else:
                frame_generator = None

            with torch.autocast(DEVICE, dtype=DTYPE):
                result = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt if negative_prompt else None,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    width=width,
                    height=height,
                    generator=frame_generator,
                )

            frames.append(result.images[0])

        self.last_video_frames = frames

        if progress_callback:
            progress_callback(100, "Video frames generated!")

        return frames

    def save_image(self, image, filename: str = None) -> Path:
        """Save generated image."""
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"generated_{timestamp}.png"

        filepath = self.output_dir / filename
        image.save(filepath)
        return filepath

    def save_video(self, frames: List[Any], filename: str = None, fps: int = 8) -> Path:
        """Save frames as video (requires moviepy or ffmpeg)."""
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"generated_{timestamp}.mp4"

        filepath = self.output_dir / filename

        # Try moviepy first
        try:
            from moviepy.editor import ImageSequenceClip
            clip = ImageSequenceClip([f.convert("RGB") for f in frames], fps=fps)
            clip.write_videofile(str(filepath), fps=fps, codec="libx264", logger=None)
            return filepath
        except ImportError:
            # Fallback: save as GIF using PIL
            gif_path = filepath.with_suffix(".gif")
            frames[0].save(
                gif_path,
                save_all=True,
                append_images=frames[1:],
                duration=int(1000 / fps),
                loop=0,
            )
            return gif_path


# ============================================================================
# MAIN APPLICATION
# ============================================================================
class AIGeneratorApp:
    """Main application window."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("🤖 AI Generator — macOS Native")
        self.root.geometry("1000x750")
        self.root.minsize(900, 650)

        # Load config
        self.config = load_config()

        # Initialize managers
        models_dir = Path(self.config.get("model_folder", DEFAULT_MODELS_DIR))
        output_dir = Path(self.config.get("output_folder", DEFAULT_OUTPUT_DIR))

        self.model_manager = ModelManager(models_dir)
        self.generation_engine = GenerationEngine(self.model_manager, output_dir)

        # State
        self.generation_thread: Optional[threading.Thread] = None
        self.is_generating = False

        # Build UI
        self._build_ui()

        # Load models on startup
        self._refresh_models()

        # Bind close event
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        """Build the complete user interface."""
        # Style
        style = ttk.Style()
        style.configure("Accent.TButton", font=("Helvetica", 11, "bold"))

        # Main container with paned window for resizable panels
        main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # ========== LEFT PANEL: CONTROLS ==========
        left_frame = ttk.Frame(main_paned, padding=5)
        main_paned.add(left_frame, weight=1)

        # --- Model Selection ---
        model_section = ttk.LabelFrame(left_frame, text="📁 Models", padding=10)
        model_section.pack(fill=tk.X, pady=(0, 10))

        # Model folder path
        folder_frame = ttk.Frame(model_section)
        folder_frame.pack(fill=tk.X, pady=(0, 5))

        self.model_folder_var = tk.StringVar(value=str(self.model_manager.models_dir))
        ttk.Entry(folder_frame, textvariable=self.model_folder_var, state="readonly").pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(folder_frame, text="Browse", command=self._browse_model_folder).pack(side=tk.LEFT, padx=(5, 0))

        # Model list with treeview for better display
        self.model_tree = ttk.Treeview(
            model_section,
            columns=("type", "size"),
            show="tree headings",
            height=8,
            selectmode="browse",
        )
        self.model_tree.heading("#0", text="Model Name")
        self.model_tree.heading("type", text="Type")
        self.model_tree.heading("size", text="Size")
        self.model_tree.column("#0", width=200)
        self.model_tree.column("type", width=80, anchor=tk.CENTER)
        self.model_tree.column("size", width=80, anchor=tk.CENTER)
        self.model_tree.pack(fill=tk.BOTH, expand=True, pady=(5, 5))

        # Scrollbar for tree
        tree_scroll = ttk.Scrollbar(model_section, orient=tk.VERTICAL, command=self.model_tree.yview)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.model_tree.configure(yscrollcommand=tree_scroll.set)

        self.model_tree.bind("<<TreeviewSelect>>", self._on_model_select)

        # Model action buttons
        model_btn_frame = ttk.Frame(model_section)
        model_btn_frame.pack(fill=tk.X, pady=(5, 0))

        ttk.Button(model_btn_frame, text="➕ Download Model", command=self._open_download_dialog).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(model_btn_frame, text="🔄 Refresh", command=self._refresh_models).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(model_btn_frame, text="🗑️ Remove", command=self._remove_model).pack(side=tk.LEFT)

        # --- Generation Parameters ---
        gen_section = ttk.LabelFrame(left_frame, text="⚙️ Generation Parameters", padding=10)
        gen_section.pack(fill=tk.X, pady=(0, 10))

        # Prompt
        ttk.Label(gen_section, text="Prompt:").pack(anchor=tk.W)
        self.prompt_text = scrolledtext.ScrolledText(gen_section, height=4, wrap=tk.WORD, font=("Helvetica", 11))
        self.prompt_text.pack(fill=tk.X, pady=(2, 10))

        # Negative prompt
        ttk.Label(gen_section, text="Negative Prompt (optional):").pack(anchor=tk.W)
        self.neg_prompt_text = scrolledtext.ScrolledText(gen_section, height=2, wrap=tk.WORD, font=("Helvetica", 10))
        self.neg_prompt_text.pack(fill=tk.X, pady=(2, 10))

        # Parameters grid
        params_grid = ttk.Frame(gen_section)
        params_grid.pack(fill=tk.X, pady=(0, 10))

        # Steps
        ttk.Label(params_grid, text="Steps:").grid(row=0, column=0, sticky=tk.W)
        self.steps_var = tk.IntVar(value=20)
        ttk.Spinbox(params_grid, from_=1, to=100, width=6, textvariable=self.steps_var).grid(row=0, column=1, sticky=tk.W, padx=(5, 20))

        # Guidance
        ttk.Label(params_grid, text="Guidance:").grid(row=0, column=2, sticky=tk.W)
        self.guidance_var = tk.DoubleVar(value=7.0)
        ttk.Spinbox(params_grid, from_=0.0, to=20.0, increment=0.5, width=6, textvariable=self.guidance_var).grid(row=0, column=3, sticky=tk.W, padx=(5, 20))

        # Seed
        ttk.Label(params_grid, text="Seed (-1=random):").grid(row=0, column=4, sticky=tk.W)
        self.seed_var = tk.IntVar(value=-1)
        ttk.Spinbox(params_grid, from_=-1, to=999999999, width=10, textvariable=self.seed_var).grid(row=0, column=5, sticky=tk.W, padx=(5, 0))

        # Size
        ttk.Label(params_grid, text="Size:").grid(row=1, column=0, sticky=tk.W, pady=(5, 0))
        self.width_var = tk.IntVar(value=512)
        self.height_var = tk.IntVar(value=512)
        size_frame = ttk.Frame(params_grid)
        size_frame.grid(row=1, column=1, columnspan=5, sticky=tk.W, pady=(5, 0))
        ttk.Combobox(size_frame, textvariable=self.width_var, values=[256, 512, 768, 1024], width=6, state="readonly").pack(side=tk.LEFT)
        ttk.Label(size_frame, text="×").pack(side=tk.LEFT, padx=2)
        ttk.Combobox(size_frame, textvariable=self.height_var, values=[256, 512, 768, 1024], width=6, state="readonly").pack(side=tk.LEFT)

        # Generate button
        self.generate_btn = ttk.Button(
            gen_section,
            text="🎨 Generate Image",
            command=self._start_generation,
            style="Accent.TButton",
            state=tk.DISABLED,
        )
        self.generate_btn.pack(fill=tk.X, ipady=8, pady=(5, 0))

        # --- Video Generation ---
        video_section = ttk.LabelFrame(left_frame, text="🎬 Video Generation (Experimental)", padding=10)
        video_section.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(video_section, text="Video Prompt:").pack(anchor=tk.W)
        self.video_prompt_text = scrolledtext.ScrolledText(video_section, height=2, wrap=tk.WORD, font=("Helvetica", 10))
        self.video_prompt_text.pack(fill=tk.X, pady=(2, 5))

        video_params = ttk.Frame(video_section)
        video_params.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(video_params, text="Frames:").pack(side=tk.LEFT)
        self.video_frames_var = tk.IntVar(value=16)
        ttk.Spinbox(video_params, from_=4, to=64, increment=4, width=5, textvariable=self.video_frames_var).pack(side=tk.LEFT, padx=(5, 20))

        ttk.Label(video_params, text="FPS:").pack(side=tk.LEFT)
        self.video_fps_var = tk.IntVar(value=8)
        ttk.Spinbox(video_params, from_=4, to=30, width=4, textvariable=self.video_fps_var).pack(side=tk.LEFT, padx=(5, 0))

        self.video_btn = ttk.Button(
            video_section,
            text="🎬 Generate Video",
            command=self._start_video_generation,
            state=tk.DISABLED,
        )
        self.video_btn.pack(fill=tk.X, ipady=5)

        # --- Status & Progress ---
        status_section = ttk.LabelFrame(left_frame, text="📊 Status", padding=10)
        status_section.pack(fill=tk.X)

        self.status_var = tk.StringVar(value="Ready — Select a model to begin")
        ttk.Label(status_section, textvariable=self.status_var, wraplength=350).pack(anchor=tk.W)

        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(status_section, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill=tk.X, pady=(5, 0))

        # Device info
        device_text = f"Device: {DEVICE.upper()} {'✓' if MPS_AVAILABLE else '✗ (CPU fallback)'}"
        ttk.Label(status_section, text=device_text, foreground="green" if MPS_AVAILABLE else "orange").pack(anchor=tk.W, pady=(5, 0))

        # ========== RIGHT PANEL: PREVIEW ==========
        right_frame = ttk.Frame(main_paned, padding=5)
        main_paned.add(right_frame, weight=1)

        # Preview area
        preview_section = ttk.LabelFrame(right_frame, text="🖼️ Preview", padding=10)
        preview_section.pack(fill=tk.BOTH, expand=True)

        # Canvas for image display
        self.canvas = tk.Canvas(
            preview_section,
            bg="#1e1e1e",
            highlightthickness=1,
            highlightbackground="#444444",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        # Placeholder text
        self.canvas_placeholder = self.canvas.create_text(
            250, 200,
            text="Generated image will appear here",
            fill="#666666",
            font=("Helvetica", 14),
        )

        # Save buttons
        save_frame = ttk.Frame(preview_section)
        save_frame.pack(fill=tk.X)

        self.save_image_btn = ttk.Button(
            save_frame,
            text="💾 Save Image",
            command=self._save_image,
            state=tk.DISABLED,
        )
        self.save_image_btn.pack(side=tk.LEFT, padx=(0, 5))

        self.save_video_btn = ttk.Button(
            save_frame,
            text="💾 Save Video/GIF",
            command=self._save_video,
            state=tk.DISABLED,
        )
        self.save_video_btn.pack(side=tk.LEFT, padx=(0, 5))

        ttk.Button(
            save_frame,
            text="📂 Open Output Folder",
            command=self._open_output_folder,
        ).pack(side=tk.RIGHT)

        # Generation info
        self.gen_info_var = tk.StringVar(value="")
        ttk.Label(preview_section, textvariable=self.gen_info_var, font=("Helvetica", 9), foreground="#888888").pack(anchor=tk.W, pady=(5, 0))

    # ========== EVENT HANDLERS ==========

    def _browse_model_folder(self):
        """Select model folder."""
        folder = filedialog.askdirectory(
            initialdir=self.model_manager.models_dir,
            title="Select Model Folder"
        )
        if folder:
            self.model_manager.models_dir = Path(folder)
            self.model_folder_var.set(folder)
            self.config["model_folder"] = folder
            save_config(self.config)
            self._refresh_models()

    def _refresh_models(self):
        """Refresh the model list from disk."""
        self.status_var.set("Scanning models...")
        self.progress_var.set(0)
        self.root.update()

        models = self.model_manager.discover_models()

        # Clear tree
        for item in self.model_tree.get_children():
            self.model_tree.delete(item)

        # Add models
        for model in models:
            size_str = f"{model['size_mb']:.0f} MB" if model['size_mb'] > 0 else "—"
            self.model_tree.insert(
                "", tk.END,
                text=model["name"],
                values=(model["type"].upper(), size_str),
                tags=(model["path"],)
            )

        if models:
            self.status_var.set(f"Found {len(models)} model(s)")
        else:
            self.status_var.set("No models found — click 'Download Model' to get started")

        self.progress_var.set(0)

    def _on_model_select(self, event=None):
        """Handle model selection."""
        selection = self.model_tree.selection()
        if not selection:
            self.generate_btn.config(state=tk.DISABLED)
            self.video_btn.config(state=tk.DISABLED)
            return

        item = selection[0]
        model_path = self.model_tree.item(item, "tags")[0]
        model_name = self.model_tree.item(item, "text")

        # Find model info
        model_info = None
        for m in self.model_manager._discovered_models:
            if m["path"] == model_path:
                model_info = m
                break

        if not model_info:
            return

        self.status_var.set(f"Loading {model_name}...")
        self.progress_var.set(0)
        self.generate_btn.config(state=tk.DISABLED)
        self.video_btn.config(state=tk.DISABLED)
        self.root.update()

        # Load in background
        def load_task():
            def progress(pct, msg):
                self.root.after(0, lambda: self._update_progress(pct, msg))

            success = self.model_manager.load_model(model_info, progress)
            self.root.after(0, lambda: self._on_load_complete(success, model_name))

        threading.Thread(target=load_task, daemon=True).start()

    def _update_progress(self, pct: int, msg: str):
        """Update progress bar and status."""
        self.progress_var.set(pct)
        self.status_var.set(msg)

    def _on_load_complete(self, success: bool, model_name: str):
        """Handle model load completion."""
        if success:
            self.status_var.set(f"✓ Ready: {model_name}")
            self.generate_btn.config(state=tk.NORMAL)
            self.video_btn.config(state=tk.NORMAL)
            # Save last model
            self.config["last_model"] = self.model_manager.current_model_info["path"] if self.model_manager.current_model_info else None
            save_config(self.config)
        else:
            self.status_var.set(f"✗ Failed to load {model_name}")
            self.generate_btn.config(state=tk.DISABLED)
            self.video_btn.config(state=tk.DISABLED)
        self.progress_var.set(0)

    def _open_download_dialog(self):
        """Open model download dialog."""
        DownloadDialog(self.root, self.model_manager, self._on_download_complete)

    def _on_download_complete(self, model_info: Dict[str, Any]):
        """Callback when download completes."""
        self._refresh_models()
        # Auto-select the new model
        for item in self.model_tree.get_children():
            if self.model_tree.item(item, "tags")[0] == model_info["path"]:
                self.model_tree.selection_set(item)
                self.model_tree.focus(item)
                self._on_model_select()
                break

    def _remove_model(self):
        """Remove selected model from disk."""
        selection = self.model_tree.selection()
        if not selection:
            return

        item = selection[0]
        model_path = self.model_tree.item(item, "tags")[0]
        model_name = self.model_tree.item(item, "text")

        if messagebox.askyesno("Confirm Delete", f"Delete '{model_name}' from disk?\nThis cannot be undone!"):
            import shutil
            try:
                shutil.rmtree(model_path, ignore_errors=True)
                self._refresh_models()
                self.status_var.set(f"Deleted {model_name}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to delete: {e}")

    def _start_generation(self):
        """Start image generation."""
        if self.is_generating:
            return

        prompt = self.prompt_text.get("1.0", tk.END).strip()
        if not prompt:
            messagebox.showwarning("Missing Prompt", "Please enter a prompt!")
            return

        if not self.model_manager.current_pipeline:
            messagebox.showwarning("No Model", "Please select and load a model first!")
            return

        self.is_generating = True
        self.generate_btn.config(state=tk.DISABLED)
        self.video_btn.config(state=tk.DISABLED)
        self.progress_var.set(0)

        # Get parameters
        neg_prompt = self.neg_prompt_text.get("1.0", tk.END).strip()
        steps = self.steps_var.get()
        guidance = self.guidance_var.get()
        seed = self.seed_var.get()
        width = self.width_var.get()
        height = self.height_var.get()

        def generation_task():
            try:
                def progress(pct, msg):
                    self.root.after(0, lambda: self._update_progress(pct, msg))

                image = self.generation_engine.generate_image(
                    prompt=prompt,
                    negative_prompt=neg_prompt,
                    steps=steps,
                    guidance=guidance,
                    width=width,
                    height=height,
                    seed=seed,
                    progress_callback=progress,
                )

                self.root.after(0, lambda: self._on_generation_complete(image, prompt, steps, guidance, seed, width, height))

            except Exception as e:
                self.root.after(0, lambda: self._on_generation_error(str(e)))

        self.generation_thread = threading.Thread(target=generation_task, daemon=True)
        self.generation_thread.start()

    def _on_generation_complete(self, image, prompt, steps, guidance, seed, width, height):
        """Handle image generation completion."""
        self.is_generating = False
        self.generate_btn.config(state=tk.NORMAL)
        self.video_btn.config(state=tk.NORMAL)
        self.progress_var.set(100)

        # Display image
        self._display_image(image)

        # Enable save
        self.save_image_btn.config(state=tk.NORMAL)

        # Update info
        self.gen_info_var.set(
            f"Prompt: {prompt[:60]}{'...' if len(prompt) > 60 else ''}  |  "
            f"Steps: {steps}  |  Guidance: {guidance}  |  Seed: {seed if seed >= 0 else 'random'}  |  "
            f"{width}×{height}"
        )

        self.status_var.set("✓ Generation complete!")

    def _on_generation_error(self, error: str):
        """Handle generation error."""
        self.is_generating = False
        self.generate_btn.config(state=tk.NORMAL)
        self.video_btn.config(state=tk.NORMAL)
        self.progress_var.set(0)
        self.status_var.set(f"✗ Error: {error[:50]}")
        messagebox.showerror("Generation Error", error)

    def _start_video_generation(self):
        """Start video generation."""
        if self.is_generating:
            return

        prompt = self.video_prompt_text.get("1.0", tk.END).strip()
        if not prompt:
            messagebox.showwarning("Missing Prompt", "Please enter a video prompt!")
            return

        if not self.model_manager.current_pipeline:
            messagebox.showwarning("No Model", "Please select and load a model first!")
            return

        self.is_generating = True
        self.generate_btn.config(state=tk.DISABLED)
        self.video_btn.config(state=tk.DISABLED)
        self.progress_var.set(0)

        frames = self.video_frames_var.get()
        fps = self.video_fps_var.get()
        steps = self.steps_var.get()
        guidance = self.guidance_var.get()
        seed = self.seed_var.get()
        width = self.width_var.get()
        height = self.height_var.get()

        def video_task():
            try:
                def progress(pct, msg):
                    self.root.after(0, lambda: self._update_progress(pct, msg))

                frames_list = self.generation_engine.generate_video(
                    prompt=prompt,
                    steps=steps,
                    guidance=guidance,
                    num_frames=frames,
                    fps=fps,
                    width=width,
                    height=height,
                    seed=seed,
                    progress_callback=progress,
                )

                self.root.after(0, lambda: self._on_video_complete(frames_list, prompt))

            except Exception as e:
                self.root.after(0, lambda: self._on_generation_error(str(e)))

        self.generation_thread = threading.Thread(target=video_task, daemon=True)
        self.generation_thread.start()

    def _on_video_complete(self, frames: List[Any], prompt: str):
        """Handle video generation completion."""
        self.is_generating = False
        self.generate_btn.config(state=tk.NORMAL)
        self.video_btn.config(state=tk.NORMAL)
        self.progress_var.set(100)

        # Show first frame
        if frames:
            self._display_image(frames[0])

        self.save_video_btn.config(state=tk.NORMAL)
        self.gen_info_var.set(f"Video: {prompt[:50]}...  |  {len(frames)} frames")
        self.status_var.set(f"✓ Video generated ({len(frames)} frames)")

    def _display_image(self, image):
        """Display PIL image on canvas."""
        # Get canvas size
        self.canvas.update_idletasks()
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()

        if canvas_w <= 1 or canvas_h <= 1:
            canvas_w, canvas_h = 500, 400

        # Calculate fit size maintaining aspect ratio
        img_w, img_h = image.size
        scale = min(canvas_w / img_w, canvas_h / img_h, 1.0)
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)

        # Resize image for display
        display_img = image.resize((new_w, new_h), Image.LANCZOS)

        # Convert to PhotoImage
        from PIL import ImageTk
        self.canvas_image = ImageTk.PhotoImage(display_img)

        # Clear canvas and draw
        self.canvas.delete("all")
        x = (canvas_w - new_w) // 2
        y = (canvas_h - new_h) // 2
        self.canvas.create_image(x, y, anchor=tk.NW, image=self.canvas_image)

    def _save_image(self):
        """Save the last generated image."""
        if not self.generation_engine.last_image:
            return

        filepath = filedialog.asksaveasfilename(
            initialdir=self.generation_engine.output_dir,
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("All Files", "*.*")],
            title="Save Image"
        )

        if filepath:
            try:
                self.generation_engine.last_image.save(filepath)
                self.status_var.set(f"✓ Saved: {Path(filepath).name}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save: {e}")

    def _save_video(self):
        """Save the last generated video frames."""
        if not self.generation_engine.last_video_frames:
            return

        filepath = filedialog.asksaveasfilename(
            initialdir=self.generation_engine.output_dir,
            defaultextension=".mp4",
            filetypes=[("MP4 Video", "*.mp4"), ("GIF Animation", "*.gif"), ("All Files", "*.*")],
            title="Save Video"
        )

        if filepath:
            try:
                self.status_var.set("Saving video...")
                self.root.update()

                saved_path = self.generation_engine.save_video(
                    self.generation_engine.last_video_frames,
                    filename=Path(filepath).name,
                    fps=self.video_fps_var.get(),
                )
                self.status_var.set(f"✓ Saved: {saved_path.name}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save video: {e}")

    def _open_output_folder(self):
        """Open output folder in Finder."""
        import subprocess
        subprocess.run(["open", str(self.generation_engine.output_dir)])

    def _on_close(self):
        """Handle window close."""
        if self.is_generating:
            if not messagebox.askokcancel("Quit", "Generation in progress. Quit anyway?"):
                return

        # Save config
        self.config["model_folder"] = str(self.model_manager.models_dir)
        save_config(self.config)

        self.root.destroy()


# ============================================================================
# DOWNLOAD DIALOG
# ============================================================================
class DownloadDialog:
    """Dialog for downloading models from Hugging Face."""

    def __init__(self, parent, model_manager: ModelManager, callback):
        self.parent = parent
        self.model_manager = model_manager
        self.callback = callback
        self.dialog = None
        self._build_dialog()

    def _build_dialog(self):
        """Build the download dialog."""
        self.dialog = tk.Toplevel(self.parent)
        self.dialog.title("📥 Download Model from Hugging Face")
        self.dialog.geometry("600x500")
        self.dialog.transient(self.parent)
        self.dialog.grab_set()

        # Center on parent
        self.dialog.update_idletasks()
        x = self.parent.winfo_x() + (self.parent.winfo_width() // 2) - 300
        y = self.parent.winfo_y() + (self.parent.winfo_height() // 2) - 250
        self.dialog.geometry(f"+{x}+{y}")

        # Main frame
        main = ttk.Frame(self.dialog, padding=15)
        main.pack(fill=tk.BOTH, expand=True)

        # Instructions
        ttk.Label(
            main,
            text="Select a recommended model or enter a custom Hugging Face repo ID:",
            wraplength=550,
        ).pack(anchor=tk.W, pady=(0, 10))

        # Model list
        list_frame = ttk.Frame(main)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        self.tree = ttk.Treeview(
            list_frame,
            columns=("type", "size", "desc"),
            show="tree headings",
            height=10,
            selectmode="browse",
        )
        self.tree.heading("#0", text="Model Name")
        self.tree.heading("type", text="Type")
        self.tree.heading("size", text="Size")
        self.tree.heading("desc", text="Description")
        self.tree.column("#0", width=180)
        self.tree.column("type", width=80, anchor=tk.CENTER)
        self.tree.column("size", width=60, anchor=tk.CENTER)
        self.tree.column("desc", width=200)

        for name, info in RECOMMENDED_MODELS.items():
            self.tree.insert("", tk.END, text=name, values=(
                info["type"].upper(),
                f"{info['size_gb']} GB",
                info["description"]
            ), tags=(info["repo_id"],))

        scroll = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.tree.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Custom repo entry
        custom_frame = ttk.LabelFrame(main, text="Custom Model", padding=10)
        custom_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(custom_frame, text="Repo ID (e.g., user/model-name):").pack(anchor=tk.W)
        self.custom_repo_var = tk.StringVar()
        ttk.Entry(custom_frame, textvariable=self.custom_repo_var).pack(fill=tk.X, pady=(2, 5))

        ttk.Label(custom_frame, text="Local folder name:").pack(anchor=tk.W)
        self.custom_name_var = tk.StringVar()
        ttk.Entry(custom_frame, textvariable=self.custom_name_var).pack(fill=tk.X, pady=(2, 0))

        # Progress
        self.dl_progress = ttk.Progressbar(main, maximum=100)
        self.dl_progress.pack(fill=tk.X, pady=(0, 5))

        self.dl_status = tk.StringVar(value="Select a model and click Download")
        ttk.Label(main, textvariable=self.dl_status).pack(anchor=tk.W, pady=(0, 10))

        # Buttons
        btn_frame = ttk.Frame(main)
        btn_frame.pack(fill=tk.X)

        ttk.Button(btn_frame, text="Cancel", command=self.dialog.destroy).pack(side=tk.RIGHT, padx=(5, 0))
        ttk.Button(
            btn_frame,
            text="⬇️ Download",
            command=self._start_download,
            style="Accent.TButton",
        ).pack(side=tk.RIGHT)

        # Bind selection
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

    def _on_select(self, event=None):
        """Handle tree selection."""
        selection = self.tree.selection()
        if selection:
            item = selection[0]
            repo_id = self.tree.item(item, "tags")[0]
            name = self.tree.item(item, "text")
            self.custom_repo_var.set(repo_id)
            self.custom_name_var.set(name.lower().replace(" ", "-"))

    def _start_download(self):
        """Start the download."""
        repo_id = self.custom_repo_var.get().strip()
        local_name = self.custom_name_var.get().strip()

        if not repo_id:
            messagebox.showwarning("Missing Info", "Please enter a repo ID")
            return

        if not local_name:
            local_name = repo_id.split("/")[-1]

        # Disable buttons
        self.dialog.nametowidget(self.dialog.winfo_children()[0].winfo_children()[-1].winfo_children()[1]).config(state=tk.DISABLED)

        def download_task():
            try:
                def progress(pct, msg):
                    self.dialog.after(0, lambda: self._update_dl_progress(pct, msg))

                model_info = self.model_manager.download_model(repo_id, local_name, progress)
                self.dialog.after(0, lambda: self._on_download_done(model_info))
            except Exception as e:
                self.dialog.after(0, lambda: self._on_download_error(str(e)))

        threading.Thread(target=download_task, daemon=True).start()

    def _update_dl_progress(self, pct: int, msg: str):
        """Update download progress."""
        self.dl_progress["value"] = pct
        self.dl_status.set(msg)

    def _on_download_done(self, model_info: Dict[str, Any]):
        """Handle download completion."""
        self.dl_progress["value"] = 100
        self.dl_status.set(f"✓ Downloaded: {model_info['name']}")
        messagebox.showinfo("Success", f"Model downloaded to:\n{model_info['path']}")
        if self.callback:
            self.callback(model_info)
        self.dialog.destroy()

    def _on_download_error(self, error: str):
        """Handle download error."""
        self.dl_progress["value"] = 0
        self.dl_status.set(f"✗ Error: {error[:50]}")
        messagebox.showerror("Download Failed", error)


# ============================================================================
# ENTRY POINT
# ============================================================================
def main():
    """Main entry point."""
    # Print startup info
    print("=" * 60)
    print("🤖 AI Generator for macOS")
    print("=" * 60)
    print(f"PyTorch: {torch.__version__ if HAS_TORCH else 'Not installed'}")
    print(f"MPS (Apple Silicon GPU): {'✓ Available' if MPS_AVAILABLE else '✗ Using CPU'}")
    print(f"Diffusers: {__import__('diffusers').__version__ if HAS_DIFFUSERS else 'Not installed'}")
    print(f"Device: {DEVICE}")
    print(f"Dtype: {DTYPE}")
    print("=" * 60)

    if not HAS_TORCH:
        print("⚠️  PyTorch not found! Please run:")
        print("   source venv/bin/activate && pip install torch torchvision")
        return 1

    if not HAS_DIFFUSERS:
        print("⚠️  Diffusers not found! Please run:")
        print("   source venv/bin/activate && pip install diffusers transformers accelerate")
        return 1

    # Create and run app
    root = tk.Tk()

    # Set macOS native appearance
    try:
        root.tk.call("tk", "scaling", 1.0)
    except Exception:
        pass

    app = AIGeneratorApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())