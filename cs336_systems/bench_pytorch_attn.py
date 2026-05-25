import argparse
import timeit
from contextlib import nullcontext

import torch
import torch.cuda.nvtx as nvtx

from cs336_basics.model import scaled_dot_product_attention


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark Pytorch Attention.")
    parser.add_argument(
        "--mixed-precision",
        choices=["fp32", "fp16", "bf16"],
        default="fp32",
        help="Use autocast mixed precision on CUDA (fp16 or bf16).",
    )
    parser.add_argument(
        "--torch-compile",
        action="store_true",
        help="Use torch.compile on scaled_dot_product_attention.",
    )
    # parser.add_argument(
    #     "--profile-memory",
    #     action="store_true",
    #     help="Record a CUDA memory snapshot for https://pytorch.org/memory_viz",
    # )
    # parser.add_argument(
    #     "--memory-snapshot-path",
    #     default="pytorch_attn_memory_snapshot.pickle",
    #     help="Output path for the CUDA memory snapshot.",
    # )
    return parser.parse_args()


def sync_device(device: str):
    if device == "cuda":
        torch.cuda.synchronize()


def autocast_context(device: str, mixed_precision: str):
    if device != "cuda" or mixed_precision == "fp32":
        return nullcontext()
    dtype = torch.float16 if mixed_precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)

def make_attn_fn(torch_compile: bool):
    if torch_compile:
        return torch.compile(scaled_dot_product_attention)
    return scaled_dot_product_attention

def run_benchmark(mixed_precision: str, torch_compile: bool):
    batch_size = 8
    d_model_list = [16, 32, 64, 128]
    seq_len_list = [256, 1024, 4096]
    warmup_steps = 20 if torch_compile else 5
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for d_model in d_model_list:
        for seq_len in seq_len_list:

            print("start profiling for d_model: ", d_model, " and seq_len: ", seq_len)
            q = torch.rand(batch_size, seq_len, d_model).to(device).requires_grad_(True)
            k = torch.rand(batch_size, seq_len, d_model).to(device).requires_grad_(True)
            v = torch.rand(batch_size, seq_len, d_model).to(device).requires_grad_(True)

            attn_fn = make_attn_fn(torch_compile)

            with autocast_context(device, mixed_precision):
                for _ in range(warmup_steps):
                    sync_device(device)
                    o = attn_fn(q, k, v)
                    sync_device(device)
                    loss = o.sum()
                    loss.backward()
                    sync_device(device)  
                    q.grad, k.grad, v.grad = None, None, None
                
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

                # begin forward
                forward_times = torch.zeros(100)
                for i in range(100):
                    with nvtx.range("forward"):
                        forward_start_time = timeit.default_timer()
                        o = attn_fn(q, k, v)
                        sync_device(device)
                        forward_end_time = timeit.default_timer()
                        forward_times[i] = forward_end_time - forward_start_time
                
                print("forward avg time: ", forward_times.mean())
                mem_before_bwd_mb = torch.cuda.memory_allocated() / (1024**2)
                print("memory before backward in MB: ", mem_before_bwd_mb)

                # begin backward
                backward_times = torch.zeros(100)
                for i in range(100):
                    o = attn_fn(q, k, v)
                    sync_device(device)
                    with nvtx.range("backward"):
                        backward_start_time = timeit.default_timer()
                        loss = o.sum()
                        loss.backward()
                        sync_device(device)
                        backward_end_time = timeit.default_timer()
                        backward_times[i] = backward_end_time - backward_start_time
                        q.grad, k.grad, v.grad = None, None, None
                
                print("backward avg time: ", backward_times.mean())
                mem_after_bwd_mb = torch.cuda.memory_allocated() / (1024**2)
                print("memory after backward in MB: ", mem_after_bwd_mb)


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        args.mixed_precision, args.torch_compile,
    )
