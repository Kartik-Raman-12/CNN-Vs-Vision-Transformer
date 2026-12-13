"""Small helpers: reproducibility, device handling, mixed precision and I/O."""

from __future__ import annotations

import contextlib
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU and GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def get_device(verbose: bool = True) -> torch.device:
    """Return the GPU if there is one, otherwise the CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if verbose:
            props = torch.cuda.get_device_properties(0)
            print(f"Using GPU: {props.name} ({props.total_memory / 1024**3:.1f} GB)")
    else:
        device = torch.device("cpu")
        if verbose:
            print("No GPU found - running on CPU (training will be very slow).\n"
                  "In Colab: Runtime > Change runtime type > T4 GPU, then re-run the notebook.")
    return device


def environment_info() -> dict:
    """Library versions and hardware, recorded alongside every result."""
    import torchvision
    try:
        import timm
        timm_version = timm.__version__
    except ImportError:  # pragma: no cover
        timm_version = None
    cuda = torch.cuda.is_available()
    return dict(
        python=platform.python_version(),
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        timm=timm_version,
        cuda=torch.version.cuda if cuda else None,
        gpu=torch.cuda.get_device_name(0) if cuda else None,
    )


def autocast(device: torch.device, enabled: bool = True):
    """fp16 autocast on CUDA; a no-op on the CPU."""
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def make_grad_scaler(device: torch.device, enabled: bool = True):
    """Gradient scaler for fp16 training (disabled on the CPU)."""
    enabled = enabled and device.type == "cuda"
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # PyTorch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _to_builtin(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def save_json(obj, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_to_builtin)
    return path


def load_json(path):
    with open(path) as f:
        return json.load(f)


def format_duration(seconds: float) -> str:
    """12.3 -> '12s', 754 -> '12m 34s', 4000 -> '1h 06m'."""
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, sec = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes}m {sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


class Timer:
    """``with Timer() as t: ...`` then read ``t.seconds``."""

    def __enter__(self):
        self._start = time.perf_counter()
        self.seconds = 0.0
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._start
        return False
