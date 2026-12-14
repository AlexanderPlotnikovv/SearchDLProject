"""Collect build and serving measurements without loading PyTorch or FAISS."""

import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def peak_rss_bytes() -> int | None:
    """Lifetime high-water mark for this process on macOS and Linux."""
    if sys.platform not in ("darwin", "linux"):
        return None
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def size_bytes(path: Path) -> int:
    """Include all files of a multi-file BM25 index."""
    if path.is_dir():
        return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())
    return path.stat().st_size


def environment() -> dict:
    """Record CPU, physical memory and package versions for reproducibility."""
    cpu, ram = platform.processor(), None
    if sys.platform == "darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        ram = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
    elif sys.platform == "linux":
        import os

        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        if Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    packages = ("numpy", "bm25s", "faiss-cpu", "sentence-transformers", "torch", "transformers")
    return dict(platform=platform.platform(), cpu=cpu, ram_bytes=ram, python=platform.python_version(),
                packages={name: version(name) for name in packages})
