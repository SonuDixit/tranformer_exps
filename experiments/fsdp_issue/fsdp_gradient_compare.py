#!/usr/bin/env python3
"""Exact per-parameter gradient comparison for conditional FSDP2 execution.

This script isolates the backward question using ONE FSDP2 parameter group:
  * rank 0 selects M1; rank 1 selects M2 (or both select M1)
  * the root module is fully_shard()-wrapped
  * a separate, unsharded reference model computes each rank's local gradient
  * reference gradients are explicitly all-reduced and divided by world size
  * each FSDP gradient shard is compared with the matching shard of the
    reference gradient, parameter by parameter

The reference is the gradient of the global mean objective:
    L = (L_rank0 + L_rank1) / world_size

Run on exactly two GPUs with torchrun. Start with --layout same.
"""
from __future__ import annotations

import argparse
import copy
import logging
import os
import re
import socket
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any, TextIO

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--routing", choices=("same", "different"), default="different")
    p.add_argument(
        "--layout",
        choices=("same", "different_same_numel"),
        default="same",
        help="Whether M1/M2 have identical per-parameter shapes or only equal total numel.",
    )
    p.add_argument(
        "--unused-grads",
        action="store_true",
        help="Enable FSDP2 zero-gradient participation for parameters unused on a rank.",
    )
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--timeout-sec", type=int, default=60)
    p.add_argument("--grad-tol", type=float, default=1e-5)
    p.add_argument("--log-dir", default="fsdp_gradient_logs/rank_logs")
    p.add_argument("--run-name", default=os.environ.get("FSDP_RUN_NAME", "grad_compare"))
    p.add_argument(
        "--fail-on-mismatch",
        action="store_true",
        help="Exit with status 2 if any parameter gradient differs from reference.",
    )
    return p.parse_args()


class Tee:
    def __init__(self, console: TextIO, log_file: TextIO) -> None:
        self.console = console
        self.log_file = log_file

    def write(self, value: str) -> int:
        self.console.write(value)
        self.log_file.write(value)
        return len(value)

    def flush(self) -> None:
        self.console.flush()
        self.log_file.flush()

    def isatty(self) -> bool:
        return self.console.isatty()

    def fileno(self) -> int:
        return self.console.fileno()

    @property
    def encoding(self) -> str:
        return getattr(self.console, "encoding", "utf-8") or "utf-8"


def setup_logging(log_dir: str, run_name: str, rank: int, local_rank: int) -> Path:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name).strip("_.") or "run"
    directory = Path(log_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / f"{safe_name}.rank{rank}.log"
    log_file = log_path.open("w", encoding="utf-8", buffering=1)
    sys.stdout = Tee(sys.stdout, log_file)  # type: ignore[assignment]
    sys.stderr = Tee(sys.stderr, log_file)  # type: ignore[assignment]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,
        force=True,
    )
    logging.captureWarnings(True)
    logging.info(
        "LOG START rank=%s local_rank=%s host=%s pid=%s file=%s",
        rank,
        local_rank,
        socket.gethostname(),
        os.getpid(),
        log_path,
    )
    return log_path


def log(rank: int, message: str) -> None:
    logging.info("[rank %d] %s", rank, message)


class SingleLinearExpert(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            self.linear.weight.fill_(value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class TwoLinearExpert(nn.Module):
    """Same total numel as M1, but two parameters with different shapes."""
    def __init__(self, value: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 2, bias=False)  # (2, 4), 8 elements
        self.fc2 = nn.Linear(2, 4, bias=False)  # (4, 2), 8 elements
        with torch.no_grad():
            self.fc1.weight.fill_(value)
            self.fc2.weight.fill_(value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


class ConditionalModel(nn.Module):
    def __init__(self, layout: str) -> None:
        super().__init__()
        self.m1 = SingleLinearExpert(1.0)
        if layout == "same":
            self.m2: nn.Module = SingleLinearExpert(2.0)
        else:
            self.m2 = TwoLinearExpert(2.0)
        self.root_scale = nn.Parameter(torch.ones(4, dtype=torch.float32))

    def forward(self, x: torch.Tensor, branch: int) -> torch.Tensor:
        y = self.m1(x) if branch == 0 else self.m2(x)
        return y * self.root_scale


def get_full_reference_gradients(
    reference: nn.Module,
    x: torch.Tensor,
    branch: int,
    rank: int,
    world_size: int,
) -> dict[str, torch.Tensor]:
    """Compute the exact global-mean reference gradient for every named param."""
    reference.zero_grad(set_to_none=True)
    ref_output = reference(x, branch)
    ref_loss = ref_output.float().square().mean()
    ref_loss.backward()

    expected: dict[str, torch.Tensor] = {}
    for name, parameter in reference.named_parameters():
        if parameter.grad is None:
            grad = torch.zeros_like(parameter, memory_format=torch.preserve_format)
        else:
            grad = parameter.grad.detach().clone()
        # All ranks participate for every parameter, in the same deterministic order.
        dist.all_reduce(grad, op=dist.ReduceOp.SUM)
        grad.div_(world_size)
        expected[name] = grad.detach().clone()
        log(
            rank,
            f"REFERENCE GRAD {name}: shape={tuple(grad.shape)} "
            f"norm={grad.float().norm().item():.8f} "
            f"max_abs={grad.float().abs().max().item():.8f}",
        )
    return expected


def is_dtensor(value: Any) -> bool:
    return hasattr(value, "to_local") and hasattr(value, "placements") and hasattr(value, "device_mesh")


def make_expected_local_shard(
    parameter: nn.Parameter,
    full_reference_grad: torch.Tensor,
    rank: int,
) -> tuple[torch.Tensor, str]:
    """Slice/pad a full reference gradient to match a FSDP2 DTensor's local shard.

    The reproducer uses the default 1-D FSDP mesh and Shard(0). The helper also
    handles Replicate placements and uneven final chunks.
    """
    if not is_dtensor(parameter):
        return full_reference_grad, "replicated/non-DTensor"

    local_parameter = parameter.to_local()
    placements = parameter.placements
    coordinates = parameter.device_mesh.get_coordinate()
    if coordinates is None:
        raise RuntimeError("Could not determine this rank's coordinate in the FSDP device mesh")
    if len(placements) != 1:
        raise NotImplementedError(
            f"This comparison currently expects a 1-D FSDP mesh; got placements={placements}"
        )

    placement = placements[0]
    if type(placement).__name__ == "Replicate":
        return full_reference_grad, "Replicate"
    if type(placement).__name__ != "Shard":
        raise NotImplementedError(f"Unsupported DTensor placement: {placement}")

    dim = int(placement.dim)
    coordinate = int(coordinates[0])
    local_size = int(local_parameter.shape[dim])
    start = coordinate * local_size
    valid = max(0, min(local_size, int(full_reference_grad.shape[dim]) - start))

    expected_local = torch.zeros_like(local_parameter, dtype=full_reference_grad.dtype)
    if valid > 0:
        src = full_reference_grad.narrow(dim, start, valid)
        expected_local.narrow(dim, 0, valid).copy_(src)
    return expected_local, f"Shard(dim={dim}, mesh_coordinate={coordinate}, start={start}, local_size={local_size})"


def local_actual_gradient(grad: torch.Tensor) -> torch.Tensor:
    if is_dtensor(grad):
        return grad.to_local().detach()
    return grad.detach()


def compare_one_parameter(
    name: str,
    parameter: nn.Parameter,
    actual_grad: torch.Tensor | None,
    full_reference_grad: torch.Tensor,
    rank: int,
    world_size: int,
    tol: float,
) -> tuple[bool, dict[str, float]]:
    expected_local, shard_description = make_expected_local_shard(
        parameter, full_reference_grad, rank
    )
    expected_f = expected_local.float()
    expected_norm = float(expected_f.norm().item())

    missing = actual_grad is None
    shape_mismatch = False
    if actual_grad is None:
        actual_f = torch.zeros_like(expected_f)
        shape_description = "actual=None"
        grad_description = "None"
    else:
        actual_local = local_actual_gradient(actual_grad).to(dtype=torch.float32)
        grad_description = (
            f"type={type(actual_grad).__name__} global_shape={tuple(actual_grad.shape)} "
            f"local_shape={tuple(actual_local.shape)}"
        )
        if is_dtensor(actual_grad):
            grad_description += f" placements={actual_grad.placements}"
        if tuple(actual_local.shape) != tuple(expected_f.shape):
            # Some builds may expose a full tensor gradient rather than DTensor grad.
            if tuple(actual_local.shape) == tuple(full_reference_grad.shape):
                expected_f = full_reference_grad.float()
                shape_description = "full gradient tensor"
            else:
                shape_mismatch = True
                shape_description = f"actual={tuple(actual_local.shape)} expected_local={tuple(expected_f.shape)}"
            actual_f = actual_local
        else:
            shape_description = f"actual_local={tuple(actual_local.shape)}"
            actual_f = actual_local

    if tuple(actual_f.shape) != tuple(expected_f.shape):
        max_abs = float("inf")
        rel_l2 = float("inf")
        actual_norm = float(actual_f.norm().item())
        matched = False
    else:
        diff = actual_f - expected_f
        max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
        actual_norm = float(actual_f.norm().item())
        denom = max(float(expected_f.norm().item()), 1e-12)
        rel_l2 = float(diff.norm().item()) / denom
        # None is correct only when the reference's expected local gradient is zero.
        matched = (not missing or expected_norm <= tol) and max_abs <= tol and not shape_mismatch

    log(
        rank,
        f"GRAD COMPARE {name}: placement={shard_description} "
        f"reference_norm={expected_norm:.8g} actual_norm={actual_norm:.8g} "
        f"max_abs_error={max_abs:.8g} relative_l2_error={rel_l2:.8g} "
        f"grad_is_none={missing} shape_mismatch={shape_mismatch} "
        f"shape_info={shape_description} grad_info={grad_description} "
        f"result={'MATCH' if matched else 'MISMATCH'}",
    )

    metric = torch.tensor(
        [1.0e30 if max_abs == float("inf") else max_abs,
         1.0 if (missing and expected_norm > tol) else 0.0,
         1.0 if shape_mismatch else 0.0,
         1.0 if not matched else 0.0],
        dtype=torch.float64,
        device=full_reference_grad.device,
    )
    dist.all_reduce(metric[0], op=dist.ReduceOp.MAX)
    dist.all_reduce(metric[1:], op=dist.ReduceOp.MAX)
    global_result = {
        "global_max_abs_error": float(metric[0].item()),
        "global_missing_nonzero_grad": float(metric[1].item()),
        "global_shape_mismatch": float(metric[2].item()),
        "global_mismatch": float(metric[3].item()),
    }
    return bool(global_result["global_mismatch"] == 0.0), global_result


def main() -> int:
    args = parse_args()
    rank = int(os.environ.get("RANK", "-1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    log_path = setup_logging(args.log_dir, args.run_name, rank, local_rank)

    if rank < 0 or local_rank < 0:
        raise RuntimeError("Launch this script with torchrun --nproc_per_node=2")
    world_size = int(os.environ.get("WORLD_SIZE", "-1"))
    if world_size != 2:
        raise RuntimeError(f"This reproducer requires exactly 2 ranks; got {world_size}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    log(rank, f"PyTorch={torch.__version__} CUDA={torch.version.cuda}")
    log(rank, f"GPU={torch.cuda.get_device_name(local_rank)} device={device}")
    log(rank, f"args={vars(args)}")
    log(rank, f"rank_log={log_path}")

    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(seconds=args.timeout_sec),
    )
    try:
        torch.manual_seed(12345)
        torch.cuda.manual_seed_all(12345)
        model = ConditionalModel(args.layout).to(device)
        reference = copy.deepcopy(model).to(device)

        branch = 0 if args.routing == "same" or rank == 0 else 1
        x = torch.tensor(
            [[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]],
            dtype=torch.float32,
            device=device,
        )
        log(rank, f"Selected branch=M{branch + 1}")

        # Compute expected gradients first, using an unwrapped reference model.
        expected_by_step: list[dict[str, torch.Tensor]] = []
        for step in range(args.steps):
            log(rank, f"STEP {step}: computing reference gradients")
            expected = get_full_reference_gradients(
                reference, x, branch, rank, world_size
            )
            expected_by_step.append(expected)

        # Only the root is wrapped: forward parameters are gathered consistently,
        # so this experiment isolates backward gradient association/reduction.
        from torch.distributed.fsdp import fully_shard
        fully_shard(model)
        if args.unused_grads:
            setter = getattr(model, "set_reduce_scatter_unused_params", None)
            if setter is None:
                raise RuntimeError(
                    "This PyTorch build does not expose "
                    "FSDPModule.set_reduce_scatter_unused_params(True)"
                )
            setter(True)
            log(rank, "Enabled set_reduce_scatter_unused_params(True)")

        dist.barrier()
        all_match = True
        for step in range(args.steps):
            model.zero_grad(set_to_none=True)
            output = model(x, branch)
            loss = output.float().square().mean()
            torch.cuda.synchronize(device)
            log(
                rank,
                f"STEP {step}: forward done output_mean={output.float().mean().item():.8f} "
                f"loss={loss.item():.8f}; starting backward",
            )
            loss.backward()
            torch.cuda.synchronize(device)
            log(rank, f"STEP {step}: backward completed")

            wrapped_parameters = dict(model.named_parameters())
            expected = expected_by_step[step]
            if set(wrapped_parameters) != set(expected):
                raise RuntimeError(
                    "Parameter-name mismatch between reference and FSDP model: "
                    f"wrapped={sorted(wrapped_parameters)} reference={sorted(expected)}"
                )

            for name, parameter in wrapped_parameters.items():
                actual_grad = parameter.grad
                ok, metrics = compare_one_parameter(
                    name=name,
                    parameter=parameter,
                    actual_grad=actual_grad,
                    full_reference_grad=expected[name],
                    rank=rank,
                    world_size=world_size,
                    tol=args.grad_tol,
                )
                all_match = all_match and ok
                log(
                    rank,
                    f"GLOBAL GRAD RESULT {name}: {metrics} "
                    f"result={'MATCH' if ok else 'MISMATCH'}",
                )

            dist.barrier()

        result = "MATCH" if all_match else "MISMATCH"
        log(rank, f"GRADIENT_COMPARISON_RESULT: {result}")
        log(rank, "Reference is the per-parameter gradient of the mean loss across both ranks.")
        return 2 if (args.fail_on_mismatch and not all_match) else 0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        logging.exception("FATAL: unhandled exception")
        raise
