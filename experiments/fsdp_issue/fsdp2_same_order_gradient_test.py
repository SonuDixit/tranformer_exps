#!/usr/bin/env python3
"""Nested-FSDP2 execution-order control.

The script supports two execution orders:

  * same: both ranks call M1 then M2; rank 0 selects M1 and rank 1 selects M2.
  * rank_reverse: rank 0 calls M1 then M2, while rank 1 calls M2 then M1;
    rank 0 selects M1 and rank 1 selects M2.

Only the selected expert's output contributes to each rank's loss graph. The
experiment uses independently wrapped M1 and M2 groups plus a root group for
root_scale, and can enable set_reduce_scatter_unused_params(True).

It compares:
  * every gathered expert parameter snapshot against its clean initial value;
  * actual forward output against a dense clean reference;
  * FSDP2 local gradient shards against a dense, zero-filled, globally averaged
    reference built from the actual per-rank forward snapshots;
  * post-SGD local parameter shards against reference updates.

Run with torchrun on exactly two CUDA GPUs. Python output is written to one
rank log per process; the bash runner also stores combined console logs.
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routing", choices=("same", "different"), default="different",
                        help="With different, rank 0 selects M1 and rank 1 selects M2.")
    parser.add_argument(
        "--execution-order",
        choices=("same", "rank_reverse"),
        default="same",
        help=(
            "same: both ranks call M1 then M2; rank_reverse: rank 0 calls M1 then M2 "
            "while rank 1 calls M2 then M1."
        ),
    )
    parser.add_argument(
        "--layout",
        choices=("same", "different_same_numel"),
        default="same",
        help="M1/M2 have identical parameter shapes, or different segmentation with equal total numel.",
    )
    parser.add_argument(
        "--wrap",
        choices=("experts", "root"),
        default="experts",
        help="'experts' wraps M1 and M2 independently before wrapping the root; 'root' wraps only the root.",
    )
    parser.add_argument(
        "--unused-grads",
        action="store_true",
        help="Enable FSDP2 set_reduce_scatter_unused_params(True) on the root FSDPModule.",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--timeout-sec", type=int, default=60)
    parser.add_argument("--grad-tol", type=float, default=1e-5)
    parser.add_argument("--param-tol", type=float, default=1e-5)
    parser.add_argument("--log-dir", default="fsdp2_same_order_logs/rank_logs")
    parser.add_argument("--run-name", default=os.environ.get("FSDP_RUN_NAME", "fsdp2_grad_test"))
    parser.add_argument(
        "--fail-on-mismatch",
        action="store_true",
        help="Exit with status 2 if any forward, gradient, or update comparison mismatches.",
    )
    return parser.parse_args()


class Tee:
    """Duplicate stdout/stderr to the terminal and the current rank's log file."""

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
    # The bash runner gives each experiment a timestamped run-name. Use append
    # as an extra safeguard against accidentally losing an earlier run.
    log_file = log_path.open("a", encoding="utf-8", buffering=1)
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
    def __init__(self, value: float, label: str) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4, bias=False)
        self.label = label
        self.last_forward_snapshot: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            self.linear.weight.fill_(value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # With fully_shard(), this runs after the expert group's all-gather.
        self.last_forward_snapshot = {
            "linear.weight": self.linear.weight.detach().clone()
        }
        return self.linear(x)


class TwoLinearExpert(nn.Module):
    """16 parameters total, split across (2,4) and (4,2) weights."""

    def __init__(self, value: float, label: str) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 2, bias=False)
        self.fc2 = nn.Linear(2, 4, bias=False)
        self.label = label
        self.last_forward_snapshot: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            self.fc1.weight.fill_(value)
            self.fc2.weight.fill_(value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Capture both full parameters as interpreted by this rank's forward.
        self.last_forward_snapshot = {
            "fc1.weight": self.fc1.weight.detach().clone(),
            "fc2.weight": self.fc2.weight.detach().clone(),
        }
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class ConditionalModel(nn.Module):
    def __init__(self, layout: str) -> None:
        super().__init__()
        self.m1 = SingleLinearExpert(1.0, "M1")
        if layout == "same":
            self.m2: nn.Module = SingleLinearExpert(2.0, "M2")
        else:
            self.m2 = TwoLinearExpert(2.0, "M2")
        self.root_scale = nn.Parameter(torch.ones(4, dtype=torch.float32))
        self.last_root_scale_snapshot: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        branch: int,
        call_both_experts: bool = True,
        execution_order: str = "m1_then_m2",
    ) -> torch.Tensor:
        # Calling model(...) triggers the root FSDP2 pre-forward hook, so the
        # root_scale parameter is unsharded before this snapshot is taken.
        self.last_root_scale_snapshot = self.root_scale.detach().clone()
        if call_both_experts:
            # Only one expert's output is selected into the loss graph, but
            # both experts execute. In rank_reverse mode, the caller supplies
            # a different order on rank 1 to deliberately mismatch collectives.
            if execution_order == "m1_then_m2":
                y1 = self.m1(x)
                y2 = self.m2(x)
            elif execution_order == "m2_then_m1":
                y2 = self.m2(x)
                y1 = self.m1(x)
            else:
                raise ValueError(f"Unsupported execution_order={execution_order!r}")
            y = y1 if branch == 0 else y2
        else:
            y = self.m1(x) if branch == 0 else self.m2(x)
        return y * self.root_scale


def wrap_model(model: nn.Module, wrap: str) -> nn.Module:
    from torch.distributed.fsdp import fully_shard

    if wrap == "experts":
        fully_shard(model.m1)
        fully_shard(model.m2)
    fully_shard(model)
    return model


def is_dtensor(value: Any) -> bool:
    return (
        hasattr(value, "to_local")
        and hasattr(value, "placements")
        and hasattr(value, "device_mesh")
    )


def as_local_tensor(value: torch.Tensor) -> torch.Tensor:
    if is_dtensor(value):
        return value.to_local().detach()
    return value.detach()


def expected_local_shard(
    parameter: nn.Parameter,
    full_tensor: torch.Tensor,
) -> tuple[torch.Tensor, str]:
    """Slice a full reference tensor to the local shard represented by parameter."""
    if not is_dtensor(parameter):
        return full_tensor.detach(), "replicated/non-DTensor"

    local_parameter = parameter.to_local()
    placements = parameter.placements
    coordinates = parameter.device_mesh.get_coordinate()
    if coordinates is None:
        raise RuntimeError("Could not determine rank coordinate in the FSDP device mesh")
    if len(placements) != 1:
        raise NotImplementedError(
            f"Expected a one-dimensional FSDP mesh, got placements={placements}"
        )

    placement = placements[0]
    if type(placement).__name__ == "Replicate":
        return full_tensor.detach(), "Replicate"
    if type(placement).__name__ != "Shard":
        raise NotImplementedError(f"Unsupported DTensor placement: {placement}")

    dim = int(placement.dim)
    coordinate = int(coordinates[0])
    local_size = int(local_parameter.shape[dim])
    start = coordinate * local_size
    valid = max(0, min(local_size, int(full_tensor.shape[dim]) - start))
    local_expected = torch.zeros_like(local_parameter, dtype=full_tensor.dtype)
    if valid > 0:
        local_expected.narrow(dim, 0, valid).copy_(full_tensor.narrow(dim, start, valid))
    return (
        local_expected,
        f"Shard(dim={dim}, coordinate={coordinate}, start={start}, local_size={local_size})",
    )


def compute_global_mean_reference_gradients(
    reference: nn.Module,
    x: torch.Tensor,
    branch: int,
    rank: int,
    world_size: int,
    label: str,
    call_both_experts: bool = True,
    execution_order: str = "m1_then_m2",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute local branch gradients, then average them by logical parameter name."""
    reference.zero_grad(set_to_none=True)
    output = reference(
        x,
        branch,
        call_both_experts=call_both_experts,
        execution_order=execution_order,
    )
    loss = output.float().square().mean()
    loss.backward()

    gradients: dict[str, torch.Tensor] = {}
    for name, parameter in reference.named_parameters():
        if parameter.grad is None:
            gradient = torch.zeros_like(parameter, memory_format=torch.preserve_format)
        else:
            gradient = parameter.grad.detach().clone()
        # Explicitly include zero gradients for parameters unused on this rank.
        dist.all_reduce(gradient, op=dist.ReduceOp.SUM)
        gradient.div_(world_size)
        gradients[name] = gradient.detach().clone()
        log(
            rank,
            f"{label} REFERENCE GRAD {name}: shape={tuple(gradient.shape)} "
            f"global_mean_norm={gradient.float().norm().item():.8g}",
        )
    return output.detach(), gradients


def make_forward_oracle(
    initial_model: ConditionalModel,
    expert_snapshots: dict[str, dict[str, torch.Tensor]],
    root_scale_snapshot: torch.Tensor,
) -> ConditionalModel:
    """Clone initial parameters and replace both experts with this rank's snapshots."""
    oracle = copy.deepcopy(initial_model)
    with torch.no_grad():
        oracle.root_scale.copy_(root_scale_snapshot)
        for module_key, oracle_module in (("m1", oracle.m1), ("m2", oracle.m2)):
            snapshot = expert_snapshots[module_key]
            parameters = dict(oracle_module.named_parameters())
            if set(parameters) != set(snapshot):
                raise RuntimeError(
                    f"Snapshot names for {module_key} differ: "
                    f"module={sorted(parameters)} snapshot={sorted(snapshot)}"
                )
            for name, parameter in parameters.items():
                parameter.copy_(snapshot[name])
    return oracle


def compare_forward_parameter_snapshots(
    initial_model: ConditionalModel,
    expert_snapshots: dict[str, dict[str, torch.Tensor]],
    rank: int,
    tolerance: float,
) -> bool:
    """Verify that both expert all-gathers produced their intended full weights."""
    local_max_error = 0.0
    for module_key, initial_module in (("m1", initial_model.m1), ("m2", initial_model.m2)):
        expected_parameters = dict(initial_module.named_parameters())
        snapshot = expert_snapshots[module_key]
        if set(expected_parameters) != set(snapshot):
            raise RuntimeError(
                f"Snapshot names for {module_key} differ: "
                f"initial={sorted(expected_parameters)} snapshot={sorted(snapshot)}"
            )
        for name, expected in expected_parameters.items():
            actual = snapshot[name]
            error = max_abs_difference(actual, expected)
            local_max_error = max(local_max_error, error)
            log(
                rank,
                f"GATHERED_PARAM_VS_INITIAL {module_key}.{name}: "
                f"expected_mean={expected.float().mean().item():.8g} "
                f"actual_mean={actual.float().mean().item():.8g} "
                f"max_abs_error={error:.8g} "
                f"result={'MATCH' if error <= tolerance else 'MISMATCH'}",
            )
    global_error = torch.tensor([local_max_error], dtype=torch.float64,
                                device=torch.device("cuda", torch.cuda.current_device()))
    dist.all_reduce(global_error, op=dist.ReduceOp.MAX)
    global_max_error = float(global_error.item())
    matched = global_max_error <= tolerance
    log(
        rank,
        f"GLOBAL_GATHERED_PARAMS_VS_INITIAL max_abs_error={global_max_error:.8g} "
        f"result={'MATCH' if matched else 'MISMATCH'} (tolerance={tolerance})",
    )
    return matched


def max_abs_difference(left: torch.Tensor, right: torch.Tensor) -> float:
    if tuple(left.shape) != tuple(right.shape):
        return float("inf")
    return float((left.detach().float() - right.detach().float()).abs().max().item())


def compare_gradient_set(
    model: nn.Module,
    expected_full: dict[str, torch.Tensor],
    rank: int,
    tolerance: float,
    label: str,
) -> bool:
    parameters = dict(model.named_parameters())
    if set(parameters) != set(expected_full):
        raise RuntimeError(
            f"{label}: parameter names differ: model={sorted(parameters)} "
            f"reference={sorted(expected_full)}"
        )

    local_mismatch = False
    for name, parameter in parameters.items():
        expected, placement = expected_local_shard(parameter, expected_full[name])
        expected = expected.float()
        grad = parameter.grad
        missing = grad is None
        if missing:
            actual = torch.zeros_like(expected)
            grad_info = "None"
        else:
            actual = as_local_tensor(grad).float()
            grad_info = (
                f"type={type(grad).__name__} global_shape={tuple(grad.shape)} "
                f"local_shape={tuple(actual.shape)}"
            )
            if is_dtensor(grad):
                grad_info += f" placements={grad.placements}"

        shape_mismatch = tuple(actual.shape) != tuple(expected.shape)
        if shape_mismatch and tuple(actual.shape) == tuple(expected_full[name].shape):
            expected = expected_full[name].float()
            shape_mismatch = False
            placement = "full gradient tensor"

        if shape_mismatch:
            max_error = float("inf")
            relative_l2 = float("inf")
            actual_norm = float(actual.float().norm().item())
            expected_norm = float(expected.float().norm().item())
            matched = False
        else:
            difference = actual - expected
            max_error = float(difference.abs().max().item()) if difference.numel() else 0.0
            expected_norm = float(expected.norm().item())
            actual_norm = float(actual.norm().item())
            relative_l2 = float(difference.norm().item()) / max(expected_norm, 1e-12)
            matched = max_error <= tolerance and not (missing and expected_norm > tolerance)

        log(
            rank,
            f"{label} GRAD COMPARE {name}: placement={placement} "
            f"expected_norm={expected_norm:.8g} actual_norm={actual_norm:.8g} "
            f"max_abs_error={max_error:.8g} relative_l2_error={relative_l2:.8g} "
            f"grad_is_none={missing} grad_info={grad_info} "
            f"result={'MATCH' if matched else 'MISMATCH'}",
        )
        local_mismatch = local_mismatch or (not matched)

    mismatch_flag = torch.tensor(
        [1 if local_mismatch else 0], dtype=torch.int32, device=torch.device("cuda", torch.cuda.current_device())
    )
    dist.all_reduce(mismatch_flag, op=dist.ReduceOp.MAX)
    global_match = mismatch_flag.item() == 0
    log(rank, f"{label} GRADIENT_COMPARISON_RESULT: {'MATCH' if global_match else 'MISMATCH'}")
    return global_match


def updated_full_parameters(
    initial_model: nn.Module,
    reference_gradients: dict[str, torch.Tensor],
    learning_rate: float,
) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach() - learning_rate * reference_gradients[name]
        for name, parameter in initial_model.named_parameters()
    }


def compare_parameter_values(
    model: nn.Module,
    expected_full: dict[str, torch.Tensor],
    rank: int,
    tolerance: float,
    label: str,
) -> bool:
    parameters = dict(model.named_parameters())
    if set(parameters) != set(expected_full):
        raise RuntimeError(
            f"{label}: parameter names differ: model={sorted(parameters)} "
            f"reference={sorted(expected_full)}"
        )

    local_mismatch = False
    for name, parameter in parameters.items():
        expected, placement = expected_local_shard(parameter, expected_full[name])
        actual = as_local_tensor(parameter).float()
        expected = expected.float()
        shape_mismatch = tuple(actual.shape) != tuple(expected.shape)
        if shape_mismatch:
            max_error = float("inf")
            actual_norm = float(actual.norm().item())
            expected_norm = float(expected.norm().item())
            matched = False
        else:
            difference = actual - expected
            max_error = float(difference.abs().max().item()) if difference.numel() else 0.0
            actual_norm = float(actual.norm().item())
            expected_norm = float(expected.norm().item())
            matched = max_error <= tolerance
        log(
            rank,
            f"{label} PARAM UPDATE COMPARE {name}: placement={placement} "
            f"expected_local_norm={expected_norm:.8g} actual_local_norm={actual_norm:.8g} "
            f"max_abs_error={max_error:.8g} result={'MATCH' if matched else 'MISMATCH'}",
        )
        local_mismatch = local_mismatch or (not matched)

    mismatch_flag = torch.tensor(
        [1 if local_mismatch else 0], dtype=torch.int32, device=torch.device("cuda", torch.cuda.current_device())
    )
    dist.all_reduce(mismatch_flag, op=dist.ReduceOp.MAX)
    global_match = mismatch_flag.item() == 0
    log(rank, f"{label} PARAMETER_UPDATE_RESULT: {'MATCH' if global_match else 'MISMATCH'}")
    return global_match


def main() -> int:
    args = parse_args()
    rank = int(os.environ.get("RANK", "-1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    log_path = setup_logging(args.log_dir, args.run_name, rank, local_rank)
    log(rank, f"Command: {' '.join(sys.argv)}")
    log(rank, f"Arguments: {vars(args)}")
    log(rank, f"PyTorch={torch.__version__} CUDA={torch.version.cuda}")

    if rank < 0 or local_rank < 0:
        raise RuntimeError("Launch this script with torchrun --nproc_per_node=2")
    world_size = int(os.environ.get("WORLD_SIZE", "-1"))
    if world_size != 2:
        raise RuntimeError(f"This test requires exactly 2 ranks; got {world_size}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    log(rank, f"GPU={torch.cuda.get_device_name(local_rank)} device={device}")
    log(rank, f"Rank log file={log_path}")

    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=args.timeout_sec))
    try:
        torch.manual_seed(12345)
        torch.cuda.manual_seed_all(12345)
        initial_model = ConditionalModel(args.layout).to(device)
        model = copy.deepcopy(initial_model)

        for module_name, module in (("M1", initial_model.m1), ("M2", initial_model.m2)):
            inventory = [(name, tuple(param.shape), param.numel()) for name, param in module.named_parameters()]
            log(rank, f"INITIAL {module_name} PARAMETER INVENTORY: {inventory}")

        model = wrap_model(model, args.wrap)
        if args.unused_grads:
            setter = getattr(model, "set_reduce_scatter_unused_params", None)
            if setter is None:
                raise RuntimeError(
                    "This PyTorch build does not expose FSDP2 "
                    "set_reduce_scatter_unused_params(); omit --unused-grads or use a build with this API."
                )
            setter(True)
            log(rank, "Enabled set_reduce_scatter_unused_params(True)")

        branch = 0 if args.routing == "same" or rank == 0 else 1
        if args.execution_order == "same":
            execution_order = "m1_then_m2"
        else:
            execution_order = "m1_then_m2" if rank == 0 else "m2_then_m1"
        x = torch.tensor(
            [[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]],
            dtype=torch.float32,
            device=device,
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
        optimizer.zero_grad(set_to_none=True)

        dist.barrier()
        log(
            rank,
            f"SELECTED BRANCH=M{branch + 1}; EXECUTION_ORDER={execution_order}; "
            f"execution_order_mode={args.execution_order}; wrap={args.wrap}; "
            f"routing={args.routing}; layout={args.layout}",
        )
        # Calling model(...) triggers the root FSDP2 pre-forward hook for root_scale.
        actual_output = model(
            x,
            branch,
            call_both_experts=True,
            execution_order=execution_order,
        )
        actual_loss = actual_output.float().square().mean()
        torch.cuda.synchronize(device)

        # Both expert snapshots are captured after their respective all-gathers.
        expert_snapshots = {
            "m1": {name: value.detach().clone()
                   for name, value in model.m1.last_forward_snapshot.items()},
            "m2": {name: value.detach().clone()
                   for name, value in model.m2.last_forward_snapshot.items()},
        }
        root_snapshot = model.last_root_scale_snapshot
        if root_snapshot is None or not expert_snapshots["m1"] or not expert_snapshots["m2"]:
            raise RuntimeError("Both expert and root parameter snapshots must be populated")

        log(
            rank,
            f"FORWARD DONE output_mean={actual_output.float().mean().item():.8f} "
            f"loss={actual_loss.item():.8f} selected=M{branch + 1} "
            f"m1_snapshot_keys={list(expert_snapshots['m1'])} "
            f"m2_snapshot_keys={list(expert_snapshots['m2'])} "
            f"root_scale_mean={root_snapshot.float().mean().item():.8f}",
        )
        for module_key in ("m1", "m2"):
            for name, value in expert_snapshots[module_key].items():
                log(
                    rank,
                    f"GATHERED FORWARD PARAM {module_key.upper()}.{name}: "
                    f"shape={tuple(value.shape)} mean={value.float().mean().item():.8f} "
                    f"first_values={value.reshape(-1)[:8].float().cpu().tolist()}",
                )
        forward_parameters_match = compare_forward_parameter_snapshots(
            initial_model, expert_snapshots, rank, args.param_tol
        )

        log(rank, "Starting FSDP2 backward")
        actual_loss.backward()
        torch.cuda.synchronize(device)
        log(rank, "FSDP2 backward completed")

        # Dense clean reference: original parameter values on each rank.
        clean_reference = copy.deepcopy(initial_model)
        clean_output, clean_gradients = compute_global_mean_reference_gradients(
            clean_reference,
            x,
            branch,
            rank,
            world_size,
            "CLEAN",
            call_both_experts=True,
            execution_order=execution_order,
        )

        # Dense forward-oracle reference: both experts are replaced with the
        # snapshots captured on this rank, then this rank's selected output is
        # differentiated. The dense gradients are averaged by logical FQN.
        oracle_reference = make_forward_oracle(
            initial_model, expert_snapshots, root_snapshot
        )
        oracle_output, oracle_gradients = compute_global_mean_reference_gradients(
            oracle_reference, x, branch, rank, world_size, "FORWARD_ORACLE",
            call_both_experts=True,
            execution_order=execution_order,
        )

        output_clean_error = max_abs_difference(actual_output, clean_output)
        output_oracle_error = max_abs_difference(actual_output, oracle_output)
        output_errors = torch.tensor(
            [output_clean_error, output_oracle_error], dtype=torch.float64, device=device
        )
        dist.all_reduce(output_errors, op=dist.ReduceOp.MAX)
        output_clean_error = float(output_errors[0].item())
        output_oracle_error = float(output_errors[1].item())
        log(rank, f"GLOBAL FORWARD_OUTPUT_VS_CLEAN_REFERENCE max_abs_error={output_clean_error:.8g}")
        log(rank, f"GLOBAL FORWARD_OUTPUT_VS_FORWARD_ORACLE max_abs_error={output_oracle_error:.8g}")

        oracle_forward_match = output_oracle_error <= args.param_tol
        log(
            rank,
            f"FORWARD_ORACLE_RECONSTRUCTION_RESULT: {'MATCH' if oracle_forward_match else 'MISMATCH'} "
            f"(tolerance={args.param_tol})",
        )
        oracle_grad_match = compare_gradient_set(
            model, oracle_gradients, rank, args.grad_tol, "FORWARD_ORACLE"
        )
        clean_grad_match = compare_gradient_set(
            model, clean_gradients, rank, args.grad_tol, "CLEAN_REFERENCE"
        )

        # SGD updates the original logical parameters using the gradients that
        # FSDP2 actually produced. Reference targets therefore start from the
        # original parameters, not the possibly-corrupted gathered snapshots.
        optimizer.step()
        torch.cuda.synchronize(device)
        log(rank, "Optimizer step completed")

        oracle_updated = updated_full_parameters(initial_model, oracle_gradients, args.lr)
        clean_updated = updated_full_parameters(initial_model, clean_gradients, args.lr)
        oracle_param_match = compare_parameter_values(
            model, oracle_updated, rank, args.param_tol, "FORWARD_ORACLE"
        )
        clean_param_match = compare_parameter_values(
            model, clean_updated, rank, args.param_tol, "CLEAN_REFERENCE"
        )

        backward_ok = oracle_forward_match and oracle_grad_match and oracle_param_match
        end_to_end_ok = (
            clean_grad_match and clean_param_match
            and output_clean_error <= args.param_tol
            and forward_parameters_match
        )
        execution_order_control_ok = backward_ok and end_to_end_ok
        log(rank, f"BACKWARD_PATH_RESULT: {'MATCH' if backward_ok else 'MISMATCH'}")
        log(rank, f"END_TO_END_CLEAN_RESULT: {'MATCH' if end_to_end_ok else 'MISMATCH'}")
        result_tag = (
            "SAME_ORDER_CONTROL_RESULT"
            if args.execution_order == "same"
            else "REVERSE_ORDER_CONTROL_RESULT"
        )
        log(
            rank,
            f"{result_tag}: {'MATCH' if execution_order_control_ok else 'MISMATCH'}",
        )
        log(
            rank,
            f"Interpretation: execution_order_mode={args.execution_order}; "
            f"rank-local order={execution_order}; selected expert=M{branch + 1}. "
            "Gathered parameter checks include both selected and unselected experts.",
        )
        dist.barrier()

        if args.fail_on_mismatch and not execution_order_control_ok:
            return 2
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
