import time
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def _get_memory_at_oom(gpu_available: bool) -> Dict[str, float]:
    if not gpu_available or not TORCH_AVAILABLE or not torch.cuda.is_available():
        return {
            "allocated_gb": 0.0,
            "reserved_gb": 0.0,
            "free_gb": 0.0
        }
    
    # CRITICAL: Use max_memory_allocated to capture true peak that caused OOM
    allocated = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
    max_reserved = torch.cuda.max_memory_reserved(0) / (1024 ** 3)
    total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    free = total - max_reserved
    
    return {
        "allocated_gb": allocated,
        "reserved_gb": max_reserved,
        "free_gb": free
    }


def capture_oom_state(
    sample_idx: int,
    error_message: str,
    gpu_available: bool = True,
) -> Dict[str, Any]:
    memory_at_oom = _get_memory_at_oom(gpu_available)
    
    return {
        "timestamp": time.time(),
        "sample_index": sample_idx,
        "error_message": str(error_message),
        "memory_at_oom": {k: round(v, 2) for k, v in memory_at_oom.items()},
        "note": "memory_at_oom uses max_memory_allocated() and max_memory_reserved() "
               "to capture true peak DURING allocation"
    }


def save_oom_report(
    oom_records: List[Dict[str, Any]],
    output_path: str,
    model_key: Optional[str] = None,
    variant: Optional[str] = None,
) -> None:
    
    
    report = {
        "model_key": model_key,
        "variant": variant,
        "num_oom_errors": len(oom_records),
        "oom_records": oom_records,
    }
    
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
