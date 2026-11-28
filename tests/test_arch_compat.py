"""
Tests for check_gpu_arch_compat — no real GPU or PyTorch required.
"""
import sys
import types
import unittest
import importlib.util
import pathlib


def make_torch_stub(arch_list, devices):
    torch_mod = types.ModuleType("torch")
    cuda_mod = types.ModuleType("torch.cuda")
    cuda_mod.get_arch_list = lambda: arch_list
    cuda_mod.get_device_capability = lambda i: devices[i][1]
    cuda_mod.is_available = lambda: True
    cuda_mod.device_count = lambda: len(devices)
    cuda_mod.get_device_name = lambda i: devices[i][0]
    torch_mod.cuda = cuda_mod
    sys.modules["torch"] = torch_mod
    sys.modules["torch.cuda"] = cuda_mod
    return torch_mod


def make_torch_info(devices):
    return {
        "cuda_available": True,
        "device_count": len(devices),
        "device_names": [d[0] for d in devices],
    }


def load_check_fn():
    path = pathlib.Path(__file__).parent.parent / "computefence" / "checks" / "environment.py"
    spec = importlib.util.spec_from_file_location("environment", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check_gpu_arch_compat


# cu124 arch list — PyTorch 2.4.1+cu124 (sm_89 in, sm_120 NOT in)
CU124 = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]


class TestArchCompat(unittest.TestCase):

    def run_check(self, arch_list, devices):
        make_torch_stub(arch_list, devices)
        fn = load_check_fn()
        return fn(make_torch_info(devices))

    def test_rtx4090_sm89_cu124_passes(self):
        """RTX 4090 (sm_89) must PASS on cu124 — was false-blocking before fix."""
        r = self.run_check(CU124, [("NVIDIA GeForce RTX 4090", (8, 9))])
        self.assertEqual(r[0]["status"], "pass", r[0]["message"])

    def test_l40s_sm89_cu124_passes(self):
        """L40S (sm_89) must PASS on cu124 — Bo Shen's card."""
        r = self.run_check(CU124, [("NVIDIA L40S", (8, 9))])
        self.assertEqual(r[0]["status"], "pass", r[0]["message"])

    def test_blackwell_sm120_not_in_cu124_blocks(self):
        """Blackwell (sm_120) must BLOCK on cu124 — sm_120 absent from list."""
        r = self.run_check(CU124, [("NVIDIA RTX PRO 4000 Blackwell", (12, 0))])
        self.assertEqual(r[0]["status"], "fail", r[0]["message"])
        self.assertIn("supported by this build:", r[0]["message"])

    def test_a40_sm86_passes(self):
        """A40 (sm_86) sanity check — must still pass."""
        r = self.run_check(CU124, [("NVIDIA A40", (8, 6))])
        self.assertEqual(r[0]["status"], "pass", r[0]["message"])

    def test_unknown_future_gpu_blocks(self):
        """A GPU not in the list must block."""
        r = self.run_check(CU124, [("NVIDIA Future GPU", (13, 0))])
        self.assertEqual(r[0]["status"], "fail")

    def test_rtx4090_sm89_real_cu124_list_passes(self):
        """RTX 4090 (sm_89) must PASS against real cu124 list which has no sm_89."""
        real_cu124 = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]
        r = self.run_check(real_cu124, [("NVIDIA GeForce RTX 4090", (8, 9))])
        self.assertEqual(r[0]["status"], "pass", r[0]["message"])

    def test_sm90_passes_on_cu124(self):
        """An sm_90 GPU must pass — exact match on the boundary."""
        r = self.run_check(CU124, [("NVIDIA H100", (9, 0))])
        self.assertEqual(r[0]["status"], "pass", r[0]["message"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
