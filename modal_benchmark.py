import glob
import io
import subprocess
import sys
from pathlib import Path

import modal

REPO = "/root/assignment2"
PROFILE_OUTPUT = "/tmp/benchmark_profile"
TORCH_TRACE_DIR = "/tmp/torch_profile"
MEMORY_SNAPSHOT = f"{REPO}/memory_snapshot.pickle"
NSYS_CLI_DEB = (
    "https://developer.nvidia.com/downloads/assets/tools/secure/"
    "nsight-systems/2026_2/NsightSystems-linux-cli-public-2026.2.1.210-3763964.deb"
)

app = modal.App("cs336-benchmark")

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04", add_python="3.11")
    .apt_install("wget", "git")
    .run_commands(
        f"wget -qO /tmp/nsight-cli.deb '{NSYS_CLI_DEB}'",
        "apt-get update",
        "DEBIAN_FRONTEND=noninteractive apt-get install -y /tmp/nsight-cli.deb",
    )
    .pip_install("uv")
    .workdir(REPO)
    .add_local_dir(
        ".",
        remote_path=REPO,
        ignore=[".venv", "__pycache__", ".pytest_cache", "*.egg-info"],
    )
)


def _benchmark_cmd(
    python: str,
    num_layers: int,
    d_model: int,
    num_heads: int,
    d_ff: int,
    context_length: int,
    warmup_steps: int,
    benchmark_steps: int,
    mixed_precision: str,
    profile_memory: bool,
    torch_compile: bool = False,
) -> list[str]:
    cmd = [
        python,
        "cs336_systems/benchmark.py",
        "--num-layers",
        str(num_layers),
        "--d-model",
        str(d_model),
        "--num-heads",
        str(num_heads),
        "--d-ff",
        str(d_ff),
        "--context-length",
        str(context_length),
        "--warmup-steps",
        str(warmup_steps),
        "--benchmark-steps",
        str(benchmark_steps),
        "--mixed-precision",
        mixed_precision,
        "--memory-snapshot-path",
        MEMORY_SNAPSHOT,
    ]
    if profile_memory:
        cmd.append("--profile-memory")
    if torch_compile:
        cmd.append("--torch-compile")
    return cmd


def _find_nsys_artifacts() -> list[str]:
    patterns = [
        f"{PROFILE_OUTPUT}*.nsys-rep",
        f"{PROFILE_OUTPUT}*.qdstrm",
        "/tmp/nsys-root/*.nsys-rep",
        "/tmp/nsys-root/*.qdstrm",
    ]
    artifacts: list[str] = []
    for pattern in patterns:
        artifacts.extend(glob.glob(pattern))
    return sorted(
        set(artifacts),
        key=lambda path: (not path.endswith(".nsys-rep"), path),
    )


def _run_nsys(
    trace: str,
    python: str,
    num_layers: int,
    d_model: int,
    num_heads: int,
    d_ff: int,
    context_length: int,
    warmup_steps: int,
    benchmark_steps: int,
    mixed_precision: str,
    torch_compile: bool = False,
) -> tuple[str, str]:
    cmd = [
        "nsys",
        "profile",
        f"--trace={trace}",
        "--trace-fork-before-exec=true",
        "--sample=none",
        "--cpuctxsw=none",
        "--force-overwrite=true",
        f"--output={PROFILE_OUTPUT}",
        *_benchmark_cmd(
            python,
            num_layers,
            d_model,
            num_heads,
            d_ff,
            context_length,
            warmup_steps,
            benchmark_steps,
            mixed_precision,
            profile_memory=False,
            torch_compile=torch_compile,
        ),
    ]
    result = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    return result.stdout, result.stderr


@app.function(image=image, gpu="A10G", timeout=60 * 30)
def run_benchmark(
    num_layers: int = 6,
    d_model: int = 256,
    num_heads: int = 8,
    d_ff: int = 1024,
    context_length: int = 512,
    warmup_steps: int = 5,
    benchmark_steps: int = 10,
    mixed_precision: str = "fp32",
    profile_memory: bool = False,
    torch_compile: bool = False,
    mode: str = "bench",
) -> dict[str, bytes]:
    """Modes: bench, nsys_nvtx, nsys_cuda, memory."""
    subprocess.run(["uv", "sync"], check=True, cwd=REPO)
    python = f"{REPO}/.venv/bin/python"
    artifacts: dict[str, bytes] = {}

    if mode in {"bench", "memory"}:
        result = subprocess.run(
            _benchmark_cmd(
                python,
                num_layers,
                d_model,
                num_heads,
                d_ff,
                context_length,
                warmup_steps,
                benchmark_steps,
                mixed_precision,
                profile_memory=profile_memory or mode == "memory",
                torch_compile=torch_compile,
            ),
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        print(result.stdout)
        print(result.stderr)
        if result.returncode != 0:
            raise subprocess.CalledProcessError(result.returncode, result.args)

        if profile_memory or mode == "memory":
            snapshot = Path(MEMORY_SNAPSHOT)
            if snapshot.is_file():
                artifacts[snapshot.name] = snapshot.read_bytes()

    if mode == "nsys_nvtx":
        stdout, stderr = _run_nsys(
            "nvtx",
            python,
            num_layers,
            d_model,
            num_heads,
            d_ff,
            context_length,
            warmup_steps,
            benchmark_steps,
            mixed_precision,
            torch_compile=torch_compile,
        )
        print(stdout)
        print(stderr)
        for path in _find_nsys_artifacts():
            if path.endswith(".nsys-rep"):
                artifacts[Path(path).name] = Path(path).read_bytes()

    if mode == "nsys_cuda":
        stdout, stderr = _run_nsys(
            "cuda,nvtx",
            python,
            num_layers,
            d_model,
            num_heads,
            d_ff,
            context_length,
            warmup_steps,
            benchmark_steps,
            mixed_precision,
            torch_compile=torch_compile,
        )
        print(stdout)
        print(stderr)
        for path in _find_nsys_artifacts():
            if path.endswith(".nsys-rep"):
                artifacts[Path(path).name] = Path(path).read_bytes()

    if mode.startswith("nsys_") and not artifacts:
        raise RuntimeError(f"No nsys artifacts produced for mode={mode}")

    return artifacts


@app.local_entrypoint()
def main(
    num_layers: int = 6,
    d_model: int = 256,
    num_heads: int = 8,
    d_ff: int = 1024,
    context_length: int = 512,
    warmup_steps: int = 1,
    benchmark_steps: int = 2,
    mixed_precision: str = "fp32",
    profile_memory: bool = False,
    torch_compile: bool = False,
    mode: str = "bench",
    output_dir: str = "profiles",
):
    artifacts = run_benchmark.remote(
        num_layers=num_layers,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        context_length=context_length,
        warmup_steps=warmup_steps,
        benchmark_steps=benchmark_steps,
        mixed_precision=mixed_precision,
        profile_memory=profile_memory,
        torch_compile=torch_compile,
        mode=mode,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in artifacts.items():
        path = out_dir / name
        path.write_bytes(data)
        print(f"Saved {path.resolve()}")
