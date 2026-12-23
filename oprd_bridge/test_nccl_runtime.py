import tempfile
import unittest
from pathlib import Path

from nccl_runtime import loaded_library


class LoadedLibraryTests(unittest.TestCase):
    def test_repeated_segments_and_symlinks_are_one_library(self):
        with tempfile.TemporaryDirectory() as folder:
            lib = Path(folder) / "libnccl.so.2"
            lib.touch()
            alias = Path(folder) / "libnccl.so"
            alias.symlink_to(lib)
            maps = "\n".join(f"000-100 r-xp 0 00:00 1 {p}" for p in (lib, alias, lib))
            self.assertEqual(loaded_library(maps), str(lib))

    def test_rejects_missing_or_multiple_libraries(self):
        with self.assertRaises(RuntimeError):
            loaded_library("")
        with tempfile.TemporaryDirectory() as folder:
            libs = [Path(folder) / f"libnccl.so.{n}" for n in (1, 2)]
            for lib in libs:
                lib.touch()
            maps = "\n".join(f"000-100 r-xp 0 00:00 1 {p}" for p in libs)
            with self.assertRaises(RuntimeError):
                loaded_library(maps)


if __name__ == "__main__":
    unittest.main()
