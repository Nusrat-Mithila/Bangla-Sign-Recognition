"""Pick the best torch device for this machine.

Priority: CUDA -> DirectML (AMD/Intel/NVIDIA on Windows via DX12) -> CPU.
"""

from __future__ import annotations


def pick_device():
    """Return (device, description) where device is a torch.device or string."""
    import torch

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        return torch.device("cuda:0"), f"cuda ({name})"

    try:
        import torch_directml  # type: ignore

        dml = torch_directml.device()
        name = torch_directml.device_name(torch_directml.default_device())
        return dml, f"directml ({name})"
    except Exception:
        pass

    return torch.device("cpu"), "cpu"
