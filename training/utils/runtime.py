"""Validated runtime guard and reproducibility metadata.

Paper experiments must run from the single ``medicalaifinal`` environment.
The pinned versions match the Python 3.13 / PyTorch 2.11 environment used for
the BRISC2025 MSLKNet and full-data non-SLaK baseline checkpoints.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from functools import lru_cache
from pathlib import Path


EXPECTED_ENVIRONMENT = "medicalaifinal"
EXPECTED_PYTHON = "3.13.4"
EXPECTED_PACKAGES = {
    "torch": "2.11.0+cu128",
    "torchvision": "0.26.0+cu128",
    "torchaudio": "2.11.0+cu128",
    "timm": "1.0.26",
    "numpy": "2.4.3",
    "pandas": "3.0.2",
    "scikit-learn": "1.8.0",
    "scipy": "1.17.1",
    "pillow": "12.1.1",
    "matplotlib": "3.10.8",
    "opencv-python": "4.13.0.92",
    "tqdm": "4.67.3",
    "grad-cam": "1.5.5",
    "h5py": "3.15.1",
    "thop": "0.1.1-2209072238",
    "pytest": "9.0.2",
}


@lru_cache(maxsize=1)
def project_source_fingerprint() -> str:
    """Hash executable project source so artifacts identify the exact code."""
    root = Path(__file__).resolve().parents[1]
    excluded_roots = {".git", ".pytest_cache", "data", "outputs", "evidence", "audit", "submission", "provenance", "archive", "tmp", "results", "analysis", "__pycache__"}
    source_files = [
        path
        for path in root.rglob("*.py")
        if not any(
            part in excluded_roots or part.startswith(".")
            for part in path.relative_to(root).parts
        )
    ]
    for name in ("requirements.txt",):
        candidate = root / name
        if candidate.is_file():
            source_files.append(candidate)
    digest = hashlib.sha256()
    for path in sorted(set(source_files)):
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\n")
    return digest.hexdigest()


def _distribution_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in EXPECTED_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def active_environment_name() -> str:
    """Return the active environment name without requiring conda activation."""
    conda_name = os.environ.get("CONDA_DEFAULT_ENV")
    if conda_name:
        return Path(conda_name).name
    return Path(sys.prefix).name


def runtime_fingerprint() -> str:
    """Return a stable hash of the paper-critical software stack."""
    payload = {
        "environment": EXPECTED_ENVIRONMENT,
        "python": EXPECTED_PYTHON,
        "packages": EXPECTED_PACKAGES,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def runtime_provenance() -> dict[str, object]:
    """Describe the actual interpreter, packages, CUDA runtime, and GPU."""
    import torch

    packages = _distribution_versions()
    cuda_available = bool(torch.cuda.is_available())
    cuda_device = None
    compute_capability = None
    if cuda_available:
        cuda_device = torch.cuda.get_device_name(0)
        compute_capability = ".".join(
            str(value) for value in torch.cuda.get_device_capability(0)
        )
    return {
        "runtime_provenance_version": 1,
        "runtime_environment": active_environment_name(),
        "runtime_fingerprint": runtime_fingerprint(),
        "source_fingerprint": project_source_fingerprint(),
        "python_version": platform.python_version(),
        "python_executable": str(Path(sys.executable).resolve()),
        "platform": platform.platform(),
        "software_versions": packages,
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": cuda_available,
        "cuda_device": cuda_device,
        "cuda_compute_capability": compute_capability,
    }


def result_runtime_columns() -> dict[str, object]:
    """Return flat runtime columns suitable for CSV result provenance."""
    provenance = runtime_provenance()
    software = provenance["software_versions"]
    return {
        "RuntimeFingerprint": provenance["runtime_fingerprint"],
        "SourceFingerprint": provenance["source_fingerprint"],
        "RuntimeEnvironment": provenance["runtime_environment"],
        "PythonVersion": provenance["python_version"],
        "TorchVersion": software.get("torch"),
        "TorchvisionVersion": software.get("torchvision"),
        "TimmVersion": software.get("timm"),
        "CUDARuntime": provenance["cuda_runtime"],
        "CuDNNVersion": provenance["cudnn_version"],
        "CUDADevice": provenance["cuda_device"],
        "CUDAComputeCapability": provenance["cuda_compute_capability"],
    }


def require_validated_runtime() -> None:
    """Fail before an experiment can run in an unvalidated environment."""
    problems: list[str] = []
    actual_environment = active_environment_name()
    if actual_environment.lower() != EXPECTED_ENVIRONMENT.lower():
        problems.append(
            f"environment={actual_environment!r} (expected {EXPECTED_ENVIRONMENT!r})"
        )

    actual_python = platform.python_version()
    if actual_python != EXPECTED_PYTHON:
        problems.append(f"python={actual_python!r} (expected {EXPECTED_PYTHON!r})")

    actual_packages = _distribution_versions()
    for name, expected in EXPECTED_PACKAGES.items():
        actual = actual_packages[name]
        if actual != expected:
            problems.append(f"{name}={actual!r} (expected {expected!r})")

    if problems:
        executable = Path(sys.executable).resolve()
        details = "\n  - ".join(problems)
        raise RuntimeError(
            "The MSLKNet paper pipeline is locked to the validated "
            f"{EXPECTED_ENVIRONMENT} runtime.\n"
            f"Current interpreter: {executable}\n"
            f"Mismatches:\n  - {details}\n"
            "Activate it with `conda activate medicalaifinal`, then reinstall "
            "the project requirements if any version still differs."
        )
