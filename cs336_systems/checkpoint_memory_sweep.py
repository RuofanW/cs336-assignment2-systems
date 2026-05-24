"""
Sweep peak GPU memory vs gradient-checkpoint chunk size (assignment 2, problem gradient_checkpointing b).

Each run uses a single level of checkpointing: group consecutive Transformer blocks
into chunks of size K and wrap each chunk with torch.utils.checkpoint.checkpoint.
K=0 disables checkpointing (baseline).

Example (local GPU):
  python cs336_systems/checkpoint_memory_sweep.py --preset xl

Example (one chunk size + memory_viz snapshot):
  python cs336_systems/checkpoint_memory_sweep.py --preset xl --chunk-sizes 4 \\
      --dump-snapshot profiles/checkpoint_k4.pickle --snapshot-chunk-size 4
"""

from __future__ import annotations

import argparse

import torch
from torch.utils.checkpoint import checkpoint

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW


XL_CONFIG = dict(
    num_layers=32,
    d_model=2560,
    num_heads=16,
    d_ff=10240,
    context_length=2048,
)

SMALL_CONFIG = dict(
    num_layers=6,
    d_model=256,
    num_heads=8,
    d_ff=1024,
    context_length=512,
)


def random_batch(
    batch_size: int,
    context_length: int,
    vocab_size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    mock_ids = torch.randint(0, vocab_size - 1, (1_000_000,), dtype=torch.long)
    starts = torch.randint(0, 1_000_000 - context_length - 1, (batch_size,))
    x = torch.stack([mock_ids[i : i + context_length] for i in starts])
    y = torch.stack([mock_ids[i + 1 : i + 1 + context_length] for i in starts])
    return x.to(device), y.to(device)


def forward_with_checkpointing(
    model: BasicsTransformerLM,
    input_ids: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    x = model.token_embeddings(input_ids)

    if chunk_size <= 0:
        for layer in model.layers:
            x = layer(x)
    else:
        num_layers = len(model.layers)
        start = 0
        while start < num_layers:
            end = min(start + chunk_size, num_layers)
            chunk_layers = model.layers[start:end]

            def run_chunk(hidden: torch.Tensor, layers=chunk_layers) -> torch.Tensor:
                for layer in layers:
                    hidden = layer(hidden)
                return hidden

            x = checkpoint(run_chunk, x, use_reentrant=False)
            start = end

    x = model.ln_final(x)
    return model.lm_head(x)


def run_training_step(
    model: BasicsTransformerLM,
    x: torch.Tensor,
    y: torch.Tensor,
    chunk_size: int,
    optimizer: AdamW,
) -> None:
    optimizer.zero_grad(set_to_none=True)
    out = forward_with_checkpointing(model, x, chunk_size)
    loss = cross_entropy(out, y)
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()


def format_mib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 2):.2f} MiB"


def parse_chunk_sizes(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def build_model(vocab_size: int, config: dict) -> BasicsTransformerLM:
    return BasicsTransformerLM(
        vocab_size=vocab_size,
        context_length=config["context_length"],
        num_layers=config["num_layers"],
        d_model=config["d_model"],
        num_heads=config["num_heads"],
        d_ff=config["d_ff"],
    )


def measure_chunk(
    config: dict,
    vocab_size: int,
    batch_size: int,
    chunk_size: int,
    *,
    snapshot_path: str | None = None,
) -> tuple[int, int]:
    device = "cuda"
    x, y = random_batch(batch_size, config["context_length"], vocab_size, device)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = build_model(vocab_size, config).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-3)

    if snapshot_path is not None:
        torch.cuda.memory._record_memory_history(max_entries=1_000_000)

    run_training_step(model, x, y, chunk_size, optimizer)

    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()

    if snapshot_path is not None:
        torch.cuda.memory._dump_snapshot(snapshot_path)
        torch.cuda.memory._record_memory_history(enabled=None)
        print(f"Wrote memory snapshot to {snapshot_path} (chunk_size={chunk_size})")

    del model, optimizer, x, y
    torch.cuda.empty_cache()
    return peak_allocated, peak_reserved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Peak-memory sweep over gradient-checkpoint chunk sizes.",
    )
    parser.add_argument(
        "--preset",
        choices=["xl", "small"],
        default="xl",
        help="Model size preset (xl matches the handout gradient_checkpointing setup).",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument(
        "--chunk-sizes",
        default="0,1,2,4,8,16,32",
        help="Comma-separated chunk sizes; 0 means no checkpointing.",
    )
    parser.add_argument(
        "--dump-snapshot",
        default=None,
        help="Write a memory_viz pickle for --snapshot-chunk-size after the sweep.",
    )
    parser.add_argument(
        "--snapshot-chunk-size",
        type=int,
        default=None,
        help="Chunk size for --dump-snapshot (required when --dump-snapshot is set).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this sweep.")

    if args.dump_snapshot is not None and args.snapshot_chunk_size is None:
        raise ValueError("Pass --snapshot-chunk-size when using --dump-snapshot.")

    config = XL_CONFIG if args.preset == "xl" else SMALL_CONFIG
    chunk_sizes = parse_chunk_sizes(args.chunk_sizes)

    print(
        f"preset={args.preset} batch={args.batch_size} "
        f"context={config['context_length']} layers={config['num_layers']}"
    )
    print("Each row is one full training step (forward + loss + backward + AdamW).")
    print(f"{'chunk_size':>12}  {'peak_allocated':>16}  {'peak_reserved':>16}")
    print("-" * 50)

    results: list[tuple[int, int, int]] = []
    for chunk_size in chunk_sizes:
        peak_allocated, peak_reserved = measure_chunk(
            config,
            args.vocab_size,
            args.batch_size,
            chunk_size,
        )
        results.append((chunk_size, peak_allocated, peak_reserved))
        label = "none" if chunk_size == 0 else str(chunk_size)
        print(
            f"{label:>12}  {format_mib(peak_allocated):>16}  {format_mib(peak_reserved):>16}"
        )

    if args.dump_snapshot is not None:
        print("-" * 50)
        measure_chunk(
            config,
            args.vocab_size,
            args.batch_size,
            args.snapshot_chunk_size,
            snapshot_path=args.dump_snapshot,
        )

    best = min(results, key=lambda row: row[1])
    best_label = "none" if best[0] == 0 else str(best[0])
    print("-" * 50)
    print(f"Lowest peak_allocated in this sweep: chunk_size={best_label} ({format_mib(best[1])})")
    print("For (b): compare your chosen K with K/2 and 2K around the minimum.")


if __name__ == "__main__":
    main()
