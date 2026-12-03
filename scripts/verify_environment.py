"""Phase 0 environment verification. No training and no dataset download."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from utils.paths import ENV_KEYS, load_dotenv, resolve_paths  # noqa: E402


def _print(label: str, value: object) -> None:
    print(f"{label}: {value}")


def _git_version() -> str:
    git = shutil.which("git")
    if git is None:
        return "git not found on PATH"
    completed = subprocess.run(
        [git, "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip() or completed.stderr.strip() or "unknown"


def _git_root() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return completed.stderr.strip() or "not a git repository"
    return completed.stdout.strip()


def _pip_version() -> str:
    completed = subprocess.run(
        [sys.executable, "-m", "pip", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip() or completed.stderr.strip()


def _check_venv() -> list[str]:
    issues: list[str] = []
    exe = Path(sys.executable).resolve()
    expected = (REPO_ROOT / ".venv").resolve()
    if expected.as_posix().lower() not in exe.as_posix().lower():
        issues.append(f"interpreter is not the project .venv ({exe})")
    if sys.version_info[:2] != (3, 11):
        issues.append(f"expected Python 3.11, found {sys.version.split()[0]}")
    return issues


def _verify_torch() -> list[str]:
    issues: list[str] = []
    try:
        import torch
        import torchvision
    except Exception as exc:  # noqa: BLE001 — report import failure honestly
        issues.append(f"torch/torchvision import failed: {exc}")
        return issues

    _print("torch", torch.__version__)
    _print("torchvision", torchvision.__version__)
    _print("torch.version.cuda", torch.version.cuda)
    hip = getattr(torch.version, "hip", None)
    _print("torch.version.hip", hip)
    cuda_ok = bool(torch.cuda.is_available())
    _print("torch.cuda.is_available", cuda_ok)
    if cuda_ok:
        _print("cuda.device_count", torch.cuda.device_count())
        _print("cuda.device_name", torch.cuda.get_device_name(0))
        props = torch.cuda.get_device_properties(0)
        vram_gib = props.total_memory / (1024**3)
        _print("cuda.total_memory_gib", f"{vram_gib:.2f}")
        try:
            x = torch.ones((1, 1), device="cuda")
            y = (x + 1).item()
            del x
            torch.cuda.empty_cache()
            _print("cuda.smoke_alloc", f"ok (value={y})")
        except Exception as exc:  # noqa: BLE001
            issues.append(f"CUDA tensor smoke test failed: {exc}")
            _print("cuda.smoke_alloc", f"FAILED: {exc}")
    else:
        _print("cuda.smoke_alloc", "skipped (CUDA not available)")
    return issues


def main() -> int:
    load_dotenv(REPO_ROOT / ".env")
    issues: list[str] = []

    print("=== interpreter ===")
    _print("sys.executable", sys.executable)
    _print("python", sys.version.replace("\n", " "))
    _print("platform", platform.platform())
    _print("pip", _pip_version())
    issues.extend(_check_venv())

    print("=== git ===")
    _print("git", _git_version())
    _print("repo_root", _git_root())

    print("=== paths (from environment; not hard-coded) ===")
    paths = resolve_paths()
    for field, env_key in ENV_KEYS.items():
        value = getattr(paths, field)
        set_in_env = bool(os.environ.get(env_key, "").strip())
        _print(env_key, value if value else f"<unset> (env set={set_in_env})")
        if value is not None and field != "device" and not Path(value).exists():
            issues.append(f"{env_key} does not exist: {value}")

    print("=== pytorch ===")
    issues.extend(_verify_torch())

    print("=== result ===")
    if issues:
        print("FAILED")
        for item in issues:
            print(f"- {item}")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
