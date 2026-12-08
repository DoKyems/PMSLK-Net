"""Build the vendored official SLaK CUTLASS extension on Windows.

Run this from the validated ``medicalaifinal`` environment after installing
CUDA Toolkit 12.8 in that environment.  This script does not provide or build
a PyTorch convolution fallback.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.runtime import require_validated_runtime


EXTENSION_DIRECTORY = (
    PROJECT_ROOT
    / "third_party"
    / "SLaK"
    / "cutlass"
    / "examples"
    / "19_large_depthwise_conv2d_torch_extension"
)


def find_vsdevcmd(explicit_path: str | None = None) -> Path:
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    candidates.extend(
        [
            Path(r"C:\BuildTools2022\Common7\Tools\VsDevCmd.bat"),
            Path(r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools")
            / "Common7"
            / "Tools"
            / "VsDevCmd.bat",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    vswhere_candidates = [
        Path(sys.prefix) / "Library" / "bin" / "vswhere.exe",
        Path(os.environ.get("ProgramFiles(x86)", ""))
        / "Microsoft Visual Studio"
        / "Installer"
        / "vswhere.exe",
    ]
    for vswhere in vswhere_candidates:
        if not vswhere.is_file():
            continue
        result = subprocess.run(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        installation = result.stdout.strip()
        if installation:
            candidate = (
                Path(installation) / "Common7" / "Tools" / "VsDevCmd.bat"
            )
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(
        "Visual Studio 2022 C++ Build Tools were not found. Install the "
        "MSVC x64 build tools or pass --vsdevcmd explicitly."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build SLaK's vendored official CUTLASS CUDA extension."
    )
    parser.add_argument("--vsdevcmd", default=None)
    parser.add_argument(
        "--cuda-arch-list",
        default="9.0+PTX",
        help=(
            "CUDA architecture passed to PyTorch. The default retains PTX "
            "for forward-compatible driver JIT on the RTX 5060 Ti."
        ),
    )
    parser.add_argument("--max-jobs", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    require_validated_runtime()
    if args.max_jobs < 1:
        raise ValueError("--max-jobs must be positive")

    environment_root = Path(sys.prefix).resolve()
    cuda_home = environment_root / "Library"
    nvcc = cuda_home / "bin" / "nvcc.exe"
    if not nvcc.is_file():
        raise FileNotFoundError(
            f"CUDA 12.8 compiler not found at {nvcc}. Install it with: "
            "conda install -n medicalaifinal --override-channels -c nvidia "
            "-c defaults cuda-toolkit=12.8"
        )
    nvcc_version = subprocess.run(
        [str(nvcc), "--version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if "release 12.8" not in nvcc_version:
        raise RuntimeError(f"SLaK build requires CUDA 12.8 nvcc:\n{nvcc_version}")

    vsdevcmd = find_vsdevcmd(args.vsdevcmd)
    command_environment = os.environ.copy()
    command_environment.update(
        {
            "CUDA_HOME": str(cuda_home),
            "TORCH_CUDA_ARCH_LIST": args.cuda_arch_list,
            "MAX_JOBS": str(args.max_jobs),
            "NVCC_PREPEND_FLAGS": "-allow-unsupported-compiler",
            # PyTorch's MSVC version probe cannot decode localized `cl /?`
            # output on this host. The real compile/link below remains strict.
            "TORCH_DONT_CHECK_COMPILER_ABI": "1",
            "DISTUTILS_USE_SDK": "1",
            "MSSdk": "1",
        }
    )
    batch_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".cmd",
            encoding="utf-8",
            delete=False,
        ) as batch:
            batch.write("@echo off\n")
            batch.write(f'call "{vsdevcmd}" -arch=x64\n')
            batch.write("if errorlevel 1 exit /b %errorlevel%\n")
            batch.write(
                f'"{sys.executable}" -m pip install "{EXTENSION_DIRECTORY}" '
                "--no-build-isolation --no-deps --force-reinstall\n"
            )
            batch.write("exit /b %errorlevel%\n")
            batch_path = Path(batch.name)
        subprocess.run(
            [
                os.environ.get("COMSPEC", "cmd.exe"),
                "/d",
                "/s",
                "/c",
                str(batch_path),
            ],
            cwd=EXTENSION_DIRECTORY,
            env=command_environment,
            check=True,
        )
    finally:
        if batch_path is not None:
            batch_path.unlink(missing_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import torch; import depthwise_conv2d_implicit_gemm as wrapper; "
                "print('PyTorch:', torch.__version__); "
                "print('SLaK CUTLASS wrapper:', wrapper.__file__)"
            ),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
