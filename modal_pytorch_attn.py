"""Run bench_pytorch_attn.py on Modal and save stdout locally."""

from pathlib import Path

import modal

REPO = "/root/assignment2"
BENCH_SCRIPT = f"{REPO}/cs336_systems/bench_pytorch_attn.py"

app = modal.App("cs336-pytorch-attn-bench")

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04", add_python="3.11")
    .pip_install("uv")
    .workdir(REPO)
    .add_local_dir(
        ".",
        remote_path=REPO,
        ignore=[".venv", "__pycache__", ".pytest_cache", "*.egg-info", "profiles"],
    )
)


@app.function(gpu="A10G", timeout=60 * 60, image=image)
def run_bench(
    mixed_precision: str = "fp32",
    torch_compile: bool = False,
) -> dict[str, str]:
    import subprocess

    python = f"{REPO}/.venv/bin/python"
    subprocess.run(["uv", "sync"], cwd=REPO, check=True)

    cmd = [
        python,
        BENCH_SCRIPT,
        "--mixed-precision",
        mixed_precision,
    ]
    if torch_compile:
        cmd.append("--torch-compile")

    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    prefix = "pytorch_attn_compiled" if torch_compile else "pytorch_attn"
    return {
        f"{prefix}_stdout.txt": proc.stdout,
        f"{prefix}_stderr.txt": proc.stderr,
        f"{prefix}_exit_code.txt": str(proc.returncode),
    }


@app.local_entrypoint()
def main(
    mixed_precision: str = "fp32",
    torch_compile: bool = False,
    output_dir: str = "profiles",
):
    artifacts = run_bench.remote(
        mixed_precision=mixed_precision,
        torch_compile=torch_compile,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in artifacts.items():
        path = out_dir / name
        path.write_text(data)
        print(f"Saved {path.resolve()}")

    stdout_key = "pytorch_attn_compiled_stdout.txt" if torch_compile else "pytorch_attn_stdout.txt"
    stderr_key = "pytorch_attn_compiled_stderr.txt" if torch_compile else "pytorch_attn_stderr.txt"
    exit_key = "pytorch_attn_compiled_exit_code.txt" if torch_compile else "pytorch_attn_exit_code.txt"

    print("\n--- benchmark output ---")
    print(artifacts[stdout_key])
    if artifacts[stderr_key].strip():
        print("\n--- stderr ---")
        print(artifacts[stderr_key])
    print(f"\nexit code: {artifacts[exit_key]}")
