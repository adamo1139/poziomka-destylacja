"""Identify the NCCL actually loaded by torch, not merely an installed wheel."""
import argparse
from pathlib import Path


def loaded_library(maps):
    paths = set()
    for line in maps.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and Path(fields[5]).name.startswith("libnccl.so"):
            path = Path(fields[5]).resolve(strict=True)
            paths.add(str(path))
    if len(paths) != 1:
        raise RuntimeError(f"Expected exactly one loaded NCCL library, found {sorted(paths)}")
    return paths.pop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", action="store_true")
    p.add_argument("--expect-library")
    a = p.parse_args()
    import torch
    version = torch.cuda.nccl.version()
    library = loaded_library(Path("/proc/self/maps").read_text())
    if a.expect_library and library != str(Path(a.expect_library).resolve(strict=True)):
        raise RuntimeError(f"NCCL mismatch: loaded {library}, expected {a.expect_library}")
    if a.library:
        print(library)
    else:
        print(f"torch {torch.__version__}, NCCL {version}: {library}", flush=True)


if __name__ == "__main__":
    main()
