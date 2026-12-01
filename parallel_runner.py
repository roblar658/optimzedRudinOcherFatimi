"""
Parallel execution engine for applying 8 distinct noise models and running
auto-tuned ROF denoising concurrently across all 8 variants.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
import os
import time
from typing import List, Optional, Tuple
import numpy as np

from noise_models import NOISE_MODELS, NOISE_REGISTRY
from rof_denoise import psnr, rof_denoise_autotune


@dataclass
class NoiseRunResult:
    """Result container for a single noise-type denoising task."""
    name: str
    noisy: np.ndarray
    denoised: np.ndarray
    noisy_psnr: float
    denoised_psnr: float
    estimated_std: float
    tuned_weight: float
    cycles: int
    converged: bool
    elapsed_ms: float
    weight_history: List[float] = field(default_factory=list)
    residual_history: List[float] = field(default_factory=list)


def load_image(path: str, max_dim: Optional[int] = 1024) -> np.ndarray:
    """
    Load an image from disk as float32 in [0, 1].
    Supports PNG, JPG, BMP, TIFF, WebP via Pillow (or matplotlib fallback).
    Optionally downscales very large images so interactive display stays snappy.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Image not found: {path}")

    try:
        from PIL import Image

        with Image.open(path) as im:
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGB")
            elif im.mode not in ("L", "RGB"):
                im = im.convert("RGB")

            if max_dim is not None and max(im.size) > max_dim:
                im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

            arr = np.asarray(im, dtype=np.float32) / np.float32(255.0)
    except ImportError:
        import matplotlib.image as mpimg

        arr = np.asarray(mpimg.imread(path), dtype=np.float32)
        if arr.max() > 1.0:
            arr = arr / np.float32(255.0)
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[..., :3]

    return np.clip(arr, 0.0, 1.0)


def _process_single_noise_task(args: Tuple[str, np.ndarray, float, int]) -> NoiseRunResult:
    """
    Top-level worker function (picklable for ProcessPoolExecutor on Windows/Linux/macOS).
    Generates the specified noise variant and runs auto-tuned ROF denoising.
    """
    name, clean, strength, seed = args
    noise_fn = NOISE_REGISTRY[name]

    t0 = time.perf_counter()
    noisy = noise_fn(clean, strength, seed)
    denoised, hist = rof_denoise_autotune(noisy, fast_float32=True)
    denoised = np.clip(denoised, 0.0, 1.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return NoiseRunResult(
        name=name,
        noisy=noisy,
        denoised=denoised,
        noisy_psnr=psnr(clean, noisy),
        denoised_psnr=psnr(clean, denoised),
        estimated_std=hist.target_std,
        tuned_weight=hist.weights[-1] if hist.weights else 0.0,
        cycles=len(hist.weights),
        converged=hist.converged,
        elapsed_ms=elapsed_ms,
        weight_history=list(hist.weights),
        residual_history=list(hist.residual_stds),
    )


def run_all_8_parallel(
    clean_img: np.ndarray,
    strength: float = 0.12,
    base_seed: int = 42,
    use_processes: bool = True,
    max_workers: Optional[int] = None,
) -> Tuple[List[NoiseRunResult], float]:
    """
    Apply all 8 noise types and run auto-tuned ROF denoising in parallel.
    Returns (ordered list of 8 NoiseRunResult, total wall-clock time in ms).
    """
    clean = np.clip(np.asarray(clean_img, dtype=np.float32), 0.0, 1.0)
    tasks = [
        (name, clean, float(strength), base_seed + idx)
        for idx, (name, _) in enumerate(NOISE_MODELS)
    ]
    workers = max_workers or min(8, os.cpu_count() or 4)

    t0 = time.perf_counter()
    if use_processes:
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_process_single_noise_task, tasks))
        except (PermissionError, OSError):
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_process_single_noise_task, tasks))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_process_single_noise_task, tasks))

    total_wall_ms = (time.perf_counter() - t0) * 1000.0
    return results, total_wall_ms
