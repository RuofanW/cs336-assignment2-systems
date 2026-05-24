import subprocess
from pathlib import Path

import modal

REPO = "/root/assignment2"

app = modal.App("cs336-mixed-precision")

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git")
    .pip_install("uv")
    .workdir(REPO)
    .add_local_dir(
        ".",
        remote_path=REPO,
        ignore=[".venv", "__pycache__", ".pytest_cache", "*.egg-info"],
    )
)


@app.function(image=image, gpu="A10G", timeout=60 * 10)
def run_mixed_precision() -> str:
    subprocess.run(["uv", "sync"], check=True, cwd=REPO)
    python = f"{REPO}/.venv/bin/python"
    result = subprocess.run(
        [python, "cs336_systems/mixed_precision_accumulation.py"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    print(output)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode,
            result.args,
            output=result.stdout,
            stderr=result.stderr,
        )
    return output


@app.local_entrypoint()
def main(output_file: str = "profiles/mixed_precision_output.txt"):
    output = run_mixed_precision.remote()
    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(output)
    print(f"Saved output to {path.resolve()}")
