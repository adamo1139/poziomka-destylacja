from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

from cuda_lib_paths import library_dirs


class CudaPathsTests(unittest.TestCase):
    def test_layouts_dedup_and_empty_dirs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ['nvidia/cuda_nvrtc/lib/libnvrtc.so.12',
                         'nvidia/cu13/lib/libnvrtc.so.13', 'torch/lib/libtorch.so']:
                f = root / name
                f.parent.mkdir(parents=True, exist_ok=True)
                f.touch()
            (root / 'nvidia/empty/lib').mkdir(parents=True)
            expected = {str((root / n).resolve()) for n in
                        ['nvidia/cuda_nvrtc/lib', 'nvidia/cu13/lib', 'torch/lib']}
            found = library_dirs([d, d, '', str(root / 'missing')])
            self.assertEqual(set(found), expected)
            self.assertEqual(len(found), 3)

    def test_wrapper_sets_child_only_and_preserves_args(self):
        wrapper = Path(__file__).with_name('with_cuda_libs.sh')
        with tempfile.TemporaryDirectory() as d:
            lib = Path(d) / 'nvidia/cu13/lib'
            lib.mkdir(parents=True)
            (lib / 'libnvrtc.so.13').touch()
            env = dict(os.environ, PYTHONPATH=d, LD_LIBRARY_PATH='/existing')
            code = 'import os,sys; print(os.environ["LD_LIBRARY_PATH"]); print(sys.argv[1])'
            result = subprocess.run(['bash', str(wrapper), sys.executable,
                                     '-c', code, 'argument with spaces'], env=env,
                                    capture_output=True, text=True, check=True)
            lines = result.stdout.splitlines()
            self.assertIn(str(lib), lines[0].split(':'))
            self.assertTrue(lines[0].endswith(':/existing'))
            self.assertEqual(lines[1], 'argument with spaces')
            self.assertEqual(env['LD_LIBRARY_PATH'], '/existing')


if __name__ == '__main__':
    unittest.main()
