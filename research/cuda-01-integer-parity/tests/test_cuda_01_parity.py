"""Unit tests for CUDA-01 integer kernel parity and negative controls."""
from __future__ import annotations

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORACLE_PATH = ROOT / "oracle" / "cpu_oracle.py"
SIM_SRC = ROOT / "c_kernel" / "sim_kernels.c"

spec = importlib.util.spec_from_file_location("cpu_oracle", ORACLE_PATH)
assert spec is not None and spec.loader is not None
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)


class Cuda01ParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.sim_bin = Path(cls._tmpdir.name) / "sim_kernels"
        subprocess.run(
            ["clang", "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", str(SIM_SRC), "-o", str(cls.sim_bin)],
            check=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_full_corpus_and_negative_controls(self) -> None:
        receipt = oracle.verify_all(ROOT, self.sim_bin, out_receipt=None)
        res = receipt["results"]
        self.assertEqual(res["vecadd_cases"], 8)
        self.assertEqual(res["vecadd_mismatches"], 0)
        self.assertEqual(res["reduce_cases"], 8)
        self.assertEqual(res["reduce_mismatches"], 0)
        self.assertEqual(res["negative_controls_passed"], 6)
        self.assertEqual(receipt["execution_scope"]["physical_nvidia_gpu_execution"], "not_run")

    def test_deterministic_receipt_across_two_runs(self) -> None:
        r1 = oracle.verify_all(ROOT, self.sim_bin, out_receipt=None)
        r2 = oracle.verify_all(ROOT, self.sim_bin, out_receipt=None)
        self.assertEqual(r1, r2)

    def test_boundary_tile_edges(self) -> None:
        for n in (1, 255, 256, 257):
            a = [i - 100 for i in range(n)]
            b = [200 - i for i in range(n)]
            self.assertEqual(oracle.run_sim_vecadd(self.sim_bin, a, b), [100] * n)
            total, blocks = oracle.run_sim_reduce(self.sim_bin, [1] * n)
            self.assertEqual(total, n)
            self.assertEqual(sum(blocks), n)


if __name__ == "__main__":
    unittest.main()
