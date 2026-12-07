"""Live Dual-GPU & Workstation Telemetry Utilities."""

from __future__ import annotations

import subprocess
import psutil


def get_system_telemetry() -> dict[str, object]:
    """Return live GPU0/GPU1 utilization & VRAM + system RAM/CPU stats."""
    vm = psutil.virtual_memory()
    info: dict[str, object] = {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_used_gb": round(vm.used / (1024 ** 3), 2),
        "ram_total_gb": round(vm.total / (1024 ** 3), 1),
        "gpus": [],
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "util_pct": int(parts[2]),
                        "mem_used_mb": int(parts[3]),
                        "mem_total_mb": int(parts[4]),
                        "temp_c": int(parts[5]),
                    }
                )
        info["gpus"] = gpus
    except Exception:
        pass
    return info
