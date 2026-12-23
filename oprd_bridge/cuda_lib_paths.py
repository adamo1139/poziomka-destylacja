"""Katalogi bibliotek wheel NVIDIA nalezace do uruchomionego interpretera.

Bez importu torch: LD_LIBRARY_PATH musi byc ustawione przed startem procesu.
"""
from pathlib import Path
import sys


def library_dirs(search_paths):
    result = []
    for entry in search_paths:
        if not entry:
            continue
        root = Path(entry)
        nvidia = root / "nvidia"
        # CUDA 12: nvidia/cuda_nvrtc/lib; CUDA 13: nvidia/cu13/lib.
        if nvidia.is_dir():
            for folder in sorted(nvidia.glob("*/lib")):
                if folder.is_dir() and any(folder.glob("*.so*")):
                    result.append(str(folder.resolve()))
        torch_lib = root / "torch" / "lib"
        if torch_lib.is_dir() and any(torch_lib.glob("*.so*")):
            result.append(str(torch_lib.resolve()))
    return list(dict.fromkeys(result))


if __name__ == "__main__":
    print(":".join(library_dirs(sys.path)))
