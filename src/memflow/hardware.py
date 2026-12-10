"""Best-effort hardware discovery without requiring GPU libraries."""

import os
import platform


def discover_hardware() -> dict:
    info = {"system": platform.system(), "machine": platform.machine(),
            "python": platform.python_version(), "cpu_count": os.cpu_count(),
            "accelerator": "cpu", "gpu_memory_total_bytes": None,
            "gpu_memory_available_bytes": None, "gpu_name": None}
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            info.update(accelerator="cuda", gpu_memory_total_bytes=int(total),
                        gpu_memory_available_bytes=int(free), gpu_name=torch.cuda.get_device_name())
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            info.update(accelerator="mps", gpu_name="Apple Silicon GPU")
    except ImportError:
        pass
    try:
        import psutil
        info["system_memory_total_bytes"] = psutil.virtual_memory().total
        info["system_memory_available_bytes"] = psutil.virtual_memory().available
    except ImportError:
        info["system_memory_total_bytes"] = None
        info["system_memory_available_bytes"] = None
    return info
