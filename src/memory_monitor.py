import time
from typing import Any, Dict, List, Optional

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def get_gpu_memory_stats(gpu_available: bool, use_max_allocated: bool = False) -> Dict[str, float]:
    if not gpu_available or not TORCH_AVAILABLE or not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "reserved_gb": 0.0, "free_gb": 0.0}
    
    if use_max_allocated:
        allocated = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
    else:
        allocated = torch.cuda.memory_allocated(0) / (1024 ** 3)
    
    reserved = torch.cuda.memory_reserved(0) / (1024 ** 3)
    total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    free = total - reserved
    
    return {
        "allocated_gb": allocated,
        "reserved_gb": reserved,
        "free_gb": free,
    }


def get_gpu_memory_stats_with_max_reserved(
    gpu_available: bool, use_max_allocated: bool = False
) -> Dict[str, float]:
    memory = get_gpu_memory_stats(gpu_available, use_max_allocated)
    
    if use_max_allocated and gpu_available and TORCH_AVAILABLE and torch.cuda.is_available():
        max_reserved = torch.cuda.max_memory_reserved(0) / (1024 ** 3)
        total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        memory["reserved_gb"] = max_reserved
        memory["free_gb"] = total - max_reserved
    
    return memory


def create_timeline_snapshot(
    relative_time_seconds: float,
    memory_stats: Dict[str, float],
    is_peak: bool = False,
    timestamp: Optional[float] = None,
) -> Dict[str, Any]:
    return {
        "timestamp": timestamp if timestamp is not None else time.time(),
        "relative_time_seconds": round(relative_time_seconds, 2),
        "memory": {k: round(v, 2) for k, v in memory_stats.items()},
        "is_peak": is_peak,
    }


def compute_shap_peak_memory(
    shap_sample_peaks: List[Dict[str, float]],
    gpu_available: bool,
    memory_after: Dict[str, float],
) -> Dict[str, float]:
    if shap_sample_peaks:
        peak_allocated = max(m.get("allocated_gb", 0) for m in shap_sample_peaks)
        peak_reserved = max(m.get("reserved_gb", 0) for m in shap_sample_peaks)
        peak_free = min(m.get("free_gb", float("inf")) for m in shap_sample_peaks)
    else:
        if gpu_available and TORCH_AVAILABLE and torch.cuda.is_available():
            peak_allocated = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
            peak_reserved = torch.cuda.max_memory_reserved(0) / (1024 ** 3)
            total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            peak_free = total - peak_reserved
        else:
            peak_allocated = memory_after["allocated_gb"]
            peak_reserved = memory_after["reserved_gb"]
            peak_free = memory_after["free_gb"]
    
    return {
        "allocated_gb": peak_allocated,
        "reserved_gb": peak_reserved,
        "free_gb": peak_free,
    }


def get_gpu_info(gpu_available: bool) -> Dict[str, Any]:
    if not gpu_available or not TORCH_AVAILABLE or not torch.cuda.is_available():
        return {"device_name": "CPU", "total_memory_gb": None}
    
    return {
        "device_name": torch.cuda.get_device_name(0),
        "total_memory_gb": torch.cuda.get_device_properties(0).total_memory / (1024 ** 3),
    }
