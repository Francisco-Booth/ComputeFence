import os
import platform
import sys
from pathlib import Path


def describe_interpreter():
    return {
        "version": platform.python_version(),
        "executable": sys.executable,
        "prefix": sys.prefix,
        "virtual_env": os.environ.get("VIRTUAL_ENV"),
    }


def in_active_virtualenv(interpreter):
    virtual_env = interpreter["virtual_env"]
    if not virtual_env:
        return None
    try:
        return Path(interpreter["prefix"]).resolve() == Path(virtual_env).resolve()
    except OSError:
        return interpreter["prefix"] == virtual_env


def detect_torch():
    result = {
        "available": False,
        "version": None,
        "location": None,
        "cuda_available": False,
        "device_count": 0,
        "device_name": None,
        "device_names": [],
        "error": None,
    }

    try:
        import torch
    except ImportError:
        return result
    except Exception as exc:
        result["error"] = exc
        return result

    result["available"] = True
    result["version"] = getattr(torch, "__version__", "unknown")
    result["location"] = getattr(torch, "__file__", None)

    try:
        result["cuda_available"] = torch.cuda.is_available()
    except Exception as exc:
        result["error"] = exc
        return result

    if result["cuda_available"]:
        result["device_count"] = torch.cuda.device_count()
        result["device_names"] = [
            torch.cuda.get_device_name(i) for i in range(result["device_count"])
        ]
        if result["device_names"]:
            result["device_name"] = result["device_names"][0]

    return result


def check_gpu_arch_compat(torch_info):
    """Check that each visible GPU's compute capability is supported by this PyTorch build."""
    results = []
    try:
        import torch
        if not torch_info["cuda_available"]:
            return results

        try:
            arch_list = torch.cuda.get_arch_list()
        except Exception:
            return results

        if not arch_list:
            return results

        # Parse arch_list into a set of (major, minor) tuples for membership checks.
        # sm_90a and similar suffixed entries are skipped — they represent PTX variants,
        # not distinct compute capabilities.
        supported_caps = set()
        for arch in arch_list:
            if arch.startswith("sm_") and len(arch) > 3:
                digits = arch[3:]
                if len(digits) >= 2 and digits.isdigit():
                    try:
                        major = int(digits[:-1])
                        minor = int(digits[-1])
                        supported_caps.add((major, minor))
                    except ValueError:
                        pass

        if not supported_caps:
            return results

        # Build the human-readable list from the original strings (not the parsed set)
        # so the error message matches exactly what PyTorch reports.
        supported_str = ", ".join(
            arch for arch in arch_list if arch.startswith("sm_")
        )

        for i in range(torch_info["device_count"]):
            name = torch_info["device_names"][i] if i < len(torch_info["device_names"]) else f"GPU {i}"
            try:
                cap = torch.cuda.get_device_capability(i)
            except Exception:
                continue

            # Membership check: the GPU is compatible if and only if its exact
            # compute capability appears in get_arch_list(). No ceiling comparison —
            # the old ceiling logic incorrectly blocked Ada (sm_89) on cu124 builds
            # whose list ends at sm_90.
            compatible = cap in supported_caps

            if not compatible:
                results.append({
                    "id": f"gpu_arch_compat_{i}",
                    "status": "fail",
                    "message": (
                        f"{name} has compute capability sm_{cap[0]}{cap[1]}, "
                        f"which is not supported by this PyTorch build "
                        f"(supported by this build: {supported_str})"
                    ),
                    "fix": (
                        f"Install a PyTorch build that supports sm_{cap[0]}{cap[1]}: "
                        f"see https://pytorch.org/get-started/locally/"
                    ),
                })
            else:
                results.append({
                    "id": f"gpu_arch_compat_{i}",
                    "status": "pass",
                    "message": (
                        f"{name} compute capability sm_{cap[0]}{cap[1]} "
                        f"is supported by this PyTorch build"
                    ),
                })

    except Exception:
        pass

    return results