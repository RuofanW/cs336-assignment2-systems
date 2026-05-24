"""Run checkpoint_memory_sweep.py on Modal and save stdout locally."""

from pathlib import Path

import modal

REPO = "/root/assignment2"
SWEEP_SCRIPT = f"{REPO}/cs336_systems/checkpoint_memory_sweep.py"

app = modal.App("cs336-checkpoint-sweep")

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


@app.function(gpu="A10G", timeout=60 * 30, image=image)
def run_sweep(
    preset: str = "xl",
    batch_size: int = 4,
    chunk_sizes: str = "0,1,2,4,8,16,32",
    dump_snapshot: bool = False,
    snapshot_chunk_size: int | None = None,
) -> dict[str, bytes | str]:
    import subprocess

    python = f"{REPO}/.venv/bin/python"
    subprocess.run(["uv", "sync"], cwd=REPO, check=True)

    remote_snapshot = f"{REPO}/checkpoint_memory_snapshot.pickle"
    cmd = [
        python,
        SWEEP_SCRIPT,
        "--preset",
        preset,
        "--batch-size",
        str(batch_size),
        "--chunk-sizes",
        chunk_sizes,
    ]
    if dump_snapshot:
        if snapshot_chunk_size is None:
            raise ValueError("snapshot_chunk_size is required when dump_snapshot=True")
        cmd.extend(
            [
                "--dump-snapshot",
                remote_snapshot,
                "--snapshot-chunk-size",
                str(snapshot_chunk_size),
            ]
        )

    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=True)
    artifacts: dict[str, bytes | str] = {"stdout.txt": proc.stdout}
    if proc.stderr:
        artifacts["stderr.txt"] = proc.stderr
    if dump_snapshot and Path(remote_snapshot).exists():
        artifacts["checkpoint_memory_snapshot.pickle"] = Path(remote_snapshot).read_bytes()
    return artifacts


@app.local_entrypoint()
def main(
    preset: str = "xl",
    batch_size: int = 4,
    chunk_sizes: str = "0,1,2,4,8,16,32",
    dump_snapshot: bool = False,
    snapshot_chunk_size: int | None = None,
    output_dir: str = "profiles",
):
    artifacts = run_sweep.remote(
        preset=preset,
        batch_size=batch_size,
        chunk_sizes=chunk_sizes,
        dump_snapshot=dump_snapshot,
        snapshot_chunk_size=snapshot_chunk_size,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in artifacts.items():
        path = out_dir / name
        if isinstance(data, str):
            path.write_text(data)
        else:
            path.write_bytes(data)
        print(f"Saved {path.resolve()}")

    if "stdout.txt" in artifacts:
        print("\n--- sweep output ---")
        print(artifacts["stdout.txt"])
