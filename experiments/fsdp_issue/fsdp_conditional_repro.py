#!/usr/bin/env python3
"""Minimal two-rank FSDP1/FSDP2 conditional-execution reproducer.

The key experiment:
  * rank 0 executes expert M1
  * rank 1 executes expert M2
  * M1 and M2 are independently FSDP-wrapped
  * both experts have compatible all-gather signatures (same total numel/dtype)

If the ranks enter different expert all-gathers at the same collective position,
NCCL sees compatible raw buffers, not logical parameter names. The parameter
inspection inside each expert's forward checks whether the gathered weights
match that expert's known initialization.

This is a diagnostic reproducer, not a production training script.
"""

from __future__ import annotations

import argparse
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", choices=("fsdp1", "fsdp2"), default="fsdp2")
    parser.add_argument(
        "--wrap",
        choices=("root", "experts"),
        default="experts",
        help=(
            "root: one FSDP unit for the entire model; "
            "experts: separate FSDP units for M1 and M2 plus a root unit"
        ),
    )
    parser.add_argument(
        "--routing",
        choices=("different", "same"),
        default="different",
        help="different: rank 0 selects M1 and rank 1 selects M2; same: both select M1",
    )
    parser.add_argument(
        "--layout",
        choices=("same", "different_same_numel"),
        default="same",
        help=(
            "same: M1 and M2 are each one Linear(4,4); "
            "different_same_numel: M1 has one 4x4 weight, M2 has 4x2 then 2x4 weights"
        ),
    )
    parser.add_argument(
        "--dist-debug", choices=("off", "detail"), default="off",
        help="Set torch.distributed debug level before process-group initialization",
    )
    parser.add_argument(
        "--backward", action="store_true",
        help="Also run backward; use an external timeout because mismatched collectives may hang",
    )
    parser.add_argument(
        "--unused-grads", action="store_true",
        help="For FSDP2, enable set_reduce_scatter_unused_params(True) on the root",
    )
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--timeout-sec", type=int, default=60)
    parser.add_argument(
        "--log-dir",
        default=os.environ.get("FSDP_LOG_DIR", "fsdp_run_logs/rank_logs"),
        help="Directory for per-rank Python logs (stdout/stderr are also captured)",
    )
    parser.add_argument(
        "--run-name",
        default=os.environ.get("FSDP_RUN_NAME", "manual"),
        help="Prefix used for per-rank log filenames",
    )
    return parser.parse_args()


class _Tee:
    """Write Python stdout/stderr to both the terminal and a per-rank log."""

    def __init__(self, console: TextIO, log_file: TextIO) -> None:
        self.console = console
        self.log_file = log_file

    def write(self, text: str) -> int:
        self.console.write(text)
        self.log_file.write(text)
        return len(text)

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
    """Capture Python stdout, stderr, logging, and warnings in a rank-specific file."""
    safe_run_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name).strip("_.") or "run"
    path = Path(log_dir).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    log_path = path / f"{safe_run_name}.rank{rank}.log"
    log_file = log_path.open("w", encoding="utf-8", buffering=1)

    # Tee first, then configure logging so log records also pass through the tee.
    sys.stdout = _Tee(sys.stdout, log_file)  # type: ignore[assignment]
    sys.stderr = _Tee(sys.stderr, log_file)  # type: ignore[assignment]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(processName)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,
        force=True,
    )
    logging.captureWarnings(True)
    logging.info(
        "LOG START | run=%s rank=%s local_rank=%s host=%s pid=%s log_file=%s",
        safe_run_name,
        rank,
        local_rank,
        socket.gethostname(),
        os.getpid(),
        log_path,
    )
    return log_path


def log(rank: int, message: str) -> None:
    logging.info("[rank %s] %s", rank, message)


class SingleLinearExpert(nn.Module):
    """One 4x4 weight matrix, initialized to a module-specific constant."""

    def __init__(self, expected_value: float, label: str) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4, bias=False)
        self.expected_value = float(expected_value)
        self.label = label
        with torch.no_grad():
            self.linear.weight.fill_(self.expected_value)

    def _audit_parameters(self, rank: int) -> float:
        max_error = 0.0
        for name, parameter in self.named_parameters():
            value = parameter.detach().float()
            error = (value - self.expected_value).abs().max().item()
            max_error = max(max_error, error)
            preview = value.reshape(-1)[:8].cpu().tolist()
            log(
                rank,
                f"FORWARD PARAM {self.label}.{name}: "
                f"shape={tuple(value.shape)} expected={self.expected_value:.1f} "
                f"mean={value.mean().item():.4f} max_abs_error={error:.4f} "
                f"first_values={preview}",
            )
        return max_error

    def forward(self, x: torch.Tensor, rank: int) -> tuple[torch.Tensor, float]:
        error = self._audit_parameters(rank)
        return self.linear(x), error


class TwoLinearExpert(nn.Module):
    """Two weight matrices (2x4 and 4x2), total 16 parameters like M1."""

    def __init__(self, expected_value: float, label: str) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 2, bias=False)  # weight shape (2, 4): 8 elements
        self.fc2 = nn.Linear(2, 4, bias=False)  # weight shape (4, 2): 8 elements
        self.expected_value = float(expected_value)
        self.label = label
        with torch.no_grad():
            self.fc1.weight.fill_(self.expected_value)
            self.fc2.weight.fill_(self.expected_value)

    def _audit_parameters(self, rank: int) -> float:
        max_error = 0.0
        for name, parameter in self.named_parameters():
            value = parameter.detach().float()
            error = (value - self.expected_value).abs().max().item()
            max_error = max(max_error, error)
            preview = value.reshape(-1)[:8].cpu().tolist()
            log(
                rank,
                f"FORWARD PARAM {self.label}.{name}: "
                f"shape={tuple(value.shape)} expected={self.expected_value:.1f} "
                f"mean={value.mean().item():.4f} max_abs_error={error:.4f} "
                f"first_values={preview}",
            )
        return max_error

    def forward(self, x: torch.Tensor, rank: int) -> tuple[torch.Tensor, float]:
        error = self._audit_parameters(rank)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x, error


class ConditionalModel(nn.Module):
    def __init__(self, layout: str) -> None:
        super().__init__()
        self.m1 = SingleLinearExpert(expected_value=1.0, label="M1")
        if layout == "same":
            self.m2: nn.Module = SingleLinearExpert(expected_value=2.0, label="M2")
        else:
            self.m2 = TwoLinearExpert(expected_value=2.0, label="M2")

        # A small root-owned parameter ensures the root FSDP unit has a
        # collective that every rank executes before entering its selected expert.
        self.root_scale = nn.Parameter(torch.ones(4, dtype=torch.float32))

    def forward(self, x: torch.Tensor, branch: int, rank: int) -> tuple[torch.Tensor, float]:
        if branch == 0:
            y, error = self.m1(x, rank)
            selected = "M1"
        else:
            y, error = self.m2(x, rank)
            selected = "M2"

        log(rank, f"Selected {selected}; expert parameter max_abs_error={error:.6f}")
        return y * self.root_scale, error


def wrap_model(model: nn.Module, api: str, wrap: str, device: torch.device) -> nn.Module:
    if api == "fsdp1":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP1

        if wrap == "root":
            return FSDP1(model, device_id=device, use_orig_params=True)

        # Wrap children first, then the root. The root owns root_scale.
        model.m1 = FSDP1(model.m1, device_id=device, use_orig_params=True)
        model.m2 = FSDP1(model.m2, device_id=device, use_orig_params=True)
        return FSDP1(model, device_id=device, use_orig_params=True)

    # FSDP2 / composable fully_shard mutates the module in place.
    from torch.distributed.fsdp import fully_shard

    if wrap == "experts":
        fully_shard(model.m1)
        fully_shard(model.m2)
    fully_shard(model)
    return model


def main() -> int:
    args = parse_args()

    # Set up a distinct log file per torchrun process before performing checks,
    # so startup failures are recorded as well.
    rank = int(os.environ.get("RANK", "-1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    log_path = setup_logging(args.log_dir, args.run_name, rank, local_rank)
    log(rank, f"Full command: {' '.join(sys.argv)}")
    log(rank, f"Arguments: {vars(args)}")
    log(rank, f"PyTorch version: {torch.__version__}; CUDA build: {torch.version.cuda}")

    if "LOCAL_RANK" not in os.environ or "RANK" not in os.environ:
        raise RuntimeError("Launch this script with torchrun --nproc_per_node=2")

    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != 2:
        raise RuntimeError(f"This reproducer expects exactly 2 ranks; got {world_size}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; run on a machine with two CUDA GPUs")

    # Set debug level before init_process_group so the process group can install
    # its collective consistency wrapper when DETAIL is requested.
    if args.dist_debug == "detail":
        dist.set_debug_level(dist.DebugLevel.DETAIL)
    else:
        dist.set_debug_level(dist.DebugLevel.OFF)

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    log(rank, f"CUDA device: {torch.cuda.get_device_name(local_rank)}; device={device}")
    log(rank, f"Rank log file: {log_path}")
    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(seconds=args.timeout_sec),
    )

    try:
        # Identical inputs and deterministic, rank-independent model initialization.
        torch.manual_seed(12345)
        torch.cuda.manual_seed_all(12345)
        model = ConditionalModel(args.layout).to(device)

        # Print the intended logical parameter inventory before FSDP changes storage.
        for module_name, module in (("M1", model.m1), ("M2", model.m2)):
            inventory = [
                (name, tuple(param.shape), param.numel())
                for name, param in module.named_parameters()
            ]
            log(rank, f"INITIAL {module_name} parameter inventory: {inventory}")

        model = wrap_model(model, args.api, args.wrap, device)

        if args.unused_grads:
            if args.api != "fsdp2":
                raise ValueError("--unused-grads is implemented here only for --api fsdp2")
            setter = getattr(model, "set_reduce_scatter_unused_params", None)
            if setter is None:
                raise RuntimeError(
                    "This PyTorch build does not expose FSDP2 "
                    "set_reduce_scatter_unused_params(). Use a newer build that "
                    "contains this API, or omit --unused-grads."
                )
            setter(True)

        dist.barrier()

        # Use the same input on both ranks. Keep magnitudes modest for the
        # two-layer expert so this remains numerically well behaved.
        x = torch.tensor(
            [[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]],
            dtype=torch.float32,
            device=device,
        )

        branch = 0 if args.routing == "same" or rank == 0 else 1
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4) if args.backward else None

        for step in range(args.steps):
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            log(
                rank,
                f"STEP {step}: api={args.api} wrap={args.wrap} "
                f"routing={args.routing} layout={args.layout} "
                f"dist_debug={args.dist_debug} branch=M{branch + 1}",
            )

            y, parameter_error = model(x, branch, rank)
            loss = y.square().mean()
            torch.cuda.synchronize(device)

            log(
                rank,
                f"FORWARD DONE: output_shape={tuple(y.shape)} "
                f"output_mean={y.float().mean().item():.6f} "
                f"loss={loss.item():.6f} parameter_error={parameter_error:.6f}",
            )

            # An all-reduce after the forward lets both ranks report a global
            # corruption metric. If the divergent all-gather did not complete,
            # this is where the process-group timeout will eventually fire.
            error_tensor = torch.tensor([parameter_error], device=device, dtype=torch.float32)
            dist.all_reduce(error_tensor, op=dist.ReduceOp.MAX)
            log(rank, f"GLOBAL max parameter error across ranks: {error_tensor.item():.6f}")

            if args.backward:
                log(rank, "Starting backward")
                loss.backward()
                torch.cuda.synchronize(device)
                log(rank, "Backward completed")
                for name, parameter in model.named_parameters():
                    grad = parameter.grad
                    if grad is None:
                        info: Any = None
                    else:
                        info = (tuple(grad.shape), float(grad.detach().float().norm().item()))
                    log(rank, f"GRAD {name}: {info}")
                assert optimizer is not None
                optimizer.step()
                log(rank, "Optimizer step completed")

            dist.barrier()

        log(rank, "Experiment completed")
        return 0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        logging.exception("FATAL: unhandled exception")
        raise
