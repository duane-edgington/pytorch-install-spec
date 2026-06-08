#!/usr/bin/env python3

import sys
import importlib
import platform


def get_package_version(package_name):
    try:
        module = importlib.import_module(package_name)
        return getattr(module, "__version__", "installed (version unknown)")
    except ImportError:
        return None


def main():
    print("=" * 70)
    print("SYSTEM")
    print("=" * 70)
    print(f"Python Version : {sys.version}")
    print(f"Platform       : {platform.platform()}")

    print("\n" + "=" * 70)
    print("PYTORCH")
    print("=" * 70)

    try:
        import torch

        print(f"PyTorch Version          : {torch.__version__}")
        print(f"CUDA Build Version       : {torch.version.cuda}")
        print(f"CUDA Available           : {torch.cuda.is_available()}")

        cudnn_version = torch.backends.cudnn.version()
        print(f"cuDNN Version            : {cudnn_version}")

        if torch.cuda.is_available():
            print(f"CUDA Device Count        : {torch.cuda.device_count()}")

            for i in range(torch.cuda.device_count()):
                print(f"GPU {i} Name             : {torch.cuda.get_device_name(i)}")

                props = torch.cuda.get_device_properties(i)
                print(
                    f"GPU {i} Compute Capability: "
                    f"{props.major}.{props.minor}"
                )

        try:
            print(f"CUDA Runtime Version     : {torch.version.cuda}")
        except Exception:
            pass

    except ImportError:
        print("PyTorch is not installed.")
        return

    print("\n" + "=" * 70)
    print("PYTORCH ECOSYSTEM PACKAGES")
    print("=" * 70)

    packages = [
        "torchvision",
        "torchaudio",
        "torchtext",
        "torchdata",
        "pytorch_lightning",
        "lightning",
        "accelerate",
        "transformers",
        "xformers",
        "triton",
    ]

    for pkg in packages:
        version = get_package_version(pkg)
        if version is not None:
            print(f"{pkg:<20} {version}")

    print("\n" + "=" * 70)
    print("CUDA DETAILS")
    print("=" * 70)

    try:
        import subprocess

        result = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode == 0:
            print(result.stdout)
        else:
            print("nvidia-smi not available")
    except Exception:
        print("nvidia-smi not available")


if __name__ == "__main__":
    main()
