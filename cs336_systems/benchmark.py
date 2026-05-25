from contextlib import nullcontext

from cs336_basics.data import *
from cs336_basics.model import *
from cs336_basics.nn_utils import *
from cs336_basics.optimizer import *
import argparse
import timeit
import torch.cuda.nvtx as nvtx


def random_generate_data(batch_size: int, context_length: int, vocab_size: int, device: str):
    mock_ids = torch.randint(0, vocab_size - 1, (1000000,), dtype=torch.long)
    sampled_starting_indexes = torch.randint(0, 1000000 - context_length - 1, (batch_size,))
    x = torch.stack([mock_ids[i : i + context_length] for i in sampled_starting_indexes])
    y = torch.stack([mock_ids[i + 1 : i + 1 + context_length] for i in sampled_starting_indexes])
    return x.to(device), y.to(device)


def sync_device(device: str):
    if device == "cuda":
        torch.cuda.synchronize()


def autocast_context(device: str, mixed_precision: str):
    if device != "cuda" or mixed_precision == "fp32":
        return nullcontext()
    dtype = torch.float16 if mixed_precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def benchmark_model(
    num_layers: int,
    d_model: int,
    num_heads: int,
    d_ff: int,
    warmup_steps: int,
    benchmark_steps: int,
    context_length: int = 512,
    mixed_precision: str = "fp32",
    profile_memory: bool = False,
    memory_snapshot_path: str = "memory_snapshot.pickle",
    torch_compile: bool = False,
):
    model = BasicsTransformerLM(
        vocab_size=10000,
        context_length=context_length,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
    )
    optimizer = AdamW(model.parameters(), lr=1e-3)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    x, y = random_generate_data(batch_size=4, context_length=context_length, vocab_size=10000, device=device)
    model.to(device)
    if torch_compile:
        model = torch.compile(model)

    if torch_compile and warmup_steps < 10:
        warmup_steps = 10

    print(f"torch_compile={torch_compile} warmup_steps={warmup_steps}")

    for _ in range(warmup_steps):
        optimizer.zero_grad()
        with autocast_context(device, mixed_precision):
            out = model(x)
            loss = cross_entropy(out, y)
        loss.backward()
        optimizer.step()

    if profile_memory:
        if device != "cuda":
            raise RuntimeError("Memory profiling requires CUDA.")
        torch.cuda.memory._record_memory_history(max_entries=1000000)

    forward_times = torch.zeros(benchmark_steps)
    backward_times = torch.zeros(benchmark_steps)
    optimizer_times = torch.zeros(benchmark_steps)
    with autocast_context(device, mixed_precision):
        for i in range(benchmark_steps):
            optimizer.zero_grad()

            with nvtx.range("forward"):
                forward_start_time = timeit.default_timer()
                out = model(x)
                sync_device(device)
                forward_end_time = timeit.default_timer()
                forward_times[i] = forward_end_time - forward_start_time
            with nvtx.range("backward"):
                backward_start_time = timeit.default_timer()
                loss = cross_entropy(out, y)
                loss.backward()
                sync_device(device)
                backward_end_time = timeit.default_timer()
                backward_times[i] = backward_end_time - backward_start_time
            with nvtx.range("optimizer"):
                optimizer_start_time = timeit.default_timer()
                optimizer.step()
                sync_device(device)
                optimizer_end_time = timeit.default_timer()
                optimizer_times[i] = optimizer_end_time - optimizer_start_time

    if profile_memory:
        torch.cuda.memory._dump_snapshot(memory_snapshot_path)
        torch.cuda.memory._record_memory_history(enabled=None)

    print(f"Forward avg time: {forward_times.mean()}")
    print(f"Backward avg time: {backward_times.mean()}")
    print(f"Optimizer avg time: {optimizer_times.mean()}")


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark Transformer training steps.")
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--benchmark-steps", type=int, default=10)
    parser.add_argument(
        "--mixed-precision",
        choices=["fp32", "fp16", "bf16"],
        default="fp32",
        help="Use autocast mixed precision on CUDA (fp16 or bf16).",
    )
    parser.add_argument(
        "--profile-memory",
        action="store_true",
        help="Record a CUDA memory snapshot for https://pytorch.org/memory_viz",
    )
    parser.add_argument(
        "--memory-snapshot-path",
        default="memory_snapshot.pickle",
        help="Output path for the CUDA memory snapshot.",
    )
    parser.add_argument(
        "--torch-compile",
        action="store_true",
        help="Use torch.compile on the full Transformer model.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    benchmark_model(
        num_layers=args.num_layers,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        warmup_steps=args.warmup_steps,
        benchmark_steps=args.benchmark_steps,
        context_length=args.context_length,
        mixed_precision=args.mixed_precision,
        profile_memory=args.profile_memory,
        memory_snapshot_path=args.memory_snapshot_path,
        torch_compile=args.torch_compile,
    )
