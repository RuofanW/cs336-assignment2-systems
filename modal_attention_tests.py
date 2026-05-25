"""Run GPU attention tests on Modal."""

from pathlib import Path

import modal

REPO = "/root/assignment2"

app = modal.App("cs336-attention-tests")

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


@app.function(gpu="A10G", timeout=60 * 20, image=image)
def run_tests(pytest_args: str = "tests/test_attention.py -q") -> dict[str, str]:
    import shlex
    import subprocess

    subprocess.run(["uv", "sync"], cwd=REPO, check=True)
    cmd = [f"{REPO}/.venv/bin/python", "-m", "pytest", *shlex.split(pytest_args)]
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    return {
        "attention_tests_stdout.txt": proc.stdout,
        "attention_tests_stderr.txt": proc.stderr,
        "attention_tests_exit_code.txt": str(proc.returncode),
    }


@app.local_entrypoint()
def main(
    pytest_args: str = "tests/test_attention.py -q",
    output_dir: str = "profiles",
):
    artifacts = run_tests.remote(pytest_args=pytest_args)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in artifacts.items():
        path = out_dir / name
        path.write_text(data)
        print(f"Saved {path.resolve()}")

    print("\n--- pytest stdout ---")
    print(artifacts["attention_tests_stdout.txt"])
    if artifacts["attention_tests_stderr.txt"].strip():
        print("\n--- pytest stderr ---")
        print(artifacts["attention_tests_stderr.txt"])
    print(f"\nexit code: {artifacts['attention_tests_exit_code.txt']}")
