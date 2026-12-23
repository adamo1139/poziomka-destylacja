"""Identify the NCCL actually loaded by torch, not merely an installed wheel."""
import argparse
import ctypes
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


def symbol_library(function):
    class DlInfo(ctypes.Structure):
        _fields_ = [("filename", ctypes.c_char_p), ("base", ctypes.c_void_p),
                    ("symbol", ctypes.c_char_p), ("address", ctypes.c_void_p)]
    info = DlInfo()
    dladdr = ctypes.CDLL(None).dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
    dladdr.restype = ctypes.c_int
    if not dladdr(ctypes.cast(function, ctypes.c_void_p), ctypes.byref(info)):
        raise RuntimeError("Cannot identify NCCL symbol provider")
    return str(Path(info.filename.decode()).resolve(strict=True))


def runtime_info():
    # LD_PRELOAD symbols take precedence in the global lookup scope. Torch may
    # additionally dlopen its wheel's absolute path: mappings alone are not proof
    # that the wheel supplies the communicator functions.
    handle = ctypes.CDLL(None)
    if not hasattr(handle, "ncclGetVersion"):
        handle = ctypes.CDLL(loaded_library(Path("/proc/self/maps").read_text()))
    library = symbol_library(handle.ncclGetVersion)
    for symbol in ("ncclCommInitRankConfig", "ncclGetUniqueId", "ncclBroadcast"):
        if symbol_library(getattr(handle, symbol)) != library:
            raise RuntimeError(f"Mixed NCCL symbol providers: {symbol}")
    version = ctypes.c_int()
    handle.ncclGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
    handle.ncclGetVersion.restype = ctypes.c_int
    if handle.ncclGetVersion(ctypes.byref(version)) != 0:
        raise RuntimeError("ncclGetVersion failed")
    code = version.value
    return library, (code // 10000, code % 10000 // 100, code % 100)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", action="store_true")
    p.add_argument("--expect-library")
    a = p.parse_args()
    import torch
    library, version = runtime_info()
    if a.expect_library and library != str(Path(a.expect_library).resolve(strict=True)):
        raise RuntimeError(f"NCCL mismatch: loaded {library}, expected {a.expect_library}")
    if a.library:
        print(library)
    else:
        print(f"torch {torch.__version__}, NCCL runtime {version}: {library}; "
              f"torch build NCCL {torch.cuda.nccl.version()}", flush=True)


if __name__ == "__main__":
    main()
