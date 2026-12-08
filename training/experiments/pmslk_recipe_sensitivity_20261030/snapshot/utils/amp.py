"""Shared, conservative CUDA AMP helpers for training code.

Model parameters, optimizer state, validation, testing, and pruning remain in
FP32.  Only the training forward/backward pass is autocast to FP16.
"""

from contextlib import nullcontext
from dataclasses import dataclass
import math

import torch


AMP_DTYPE = torch.float16


def require_finite_tensor(value, name):
    """Reject invalid forward values without replacing or clipping them."""

    if not torch.is_tensor(value):
        raise TypeError(f"{name} must be a tensor")
    if not bool(torch.isfinite(value.detach()).all().item()):
        raise FloatingPointError(f"Non-finite {name}; this run must not be reused")


def require_finite_model_state(model, context="model state"):
    """Check parameters and persistent buffers, including BN running statistics."""

    for name, value in model.state_dict().items():
        if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex()):
            require_finite_tensor(value, f"{context}: {name}")


def require_finite_optimizer_state(optimizer):
    """Check Adam/SGD state before accepting a completed training epoch."""

    for index, state in enumerate(optimizer.state.values()):
        for name, value in state.items():
            if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex()):
                require_finite_tensor(value, f"optimizer state {index}.{name}")


@dataclass(frozen=True)
class OptimizerStepResult:
    """Outcome of one GradScaler-controlled optimizer step."""

    succeeded: bool
    scale_before: float
    scale_after: float


def amp_is_enabled(device, requested=True):
    """Enable FP16 autocast only on CUDA devices."""

    return bool(requested and device.type == "cuda")


def make_grad_scaler(device, requested=True, init_scale=128.0):
    """Create a scaler using the same policy for every architecture."""

    init_scale = float(init_scale)
    if not math.isfinite(init_scale) or init_scale <= 0.0:
        raise ValueError("AMP initial scale must be a finite positive number")
    enabled = amp_is_enabled(device, requested)
    return torch.amp.GradScaler(
        device=device.type,
        init_scale=init_scale,
        enabled=enabled,
    )


def autocast_context(device, enabled):
    """Return the shared FP16 autocast context for a training forward pass."""

    if not enabled:
        return nullcontext()
    return torch.autocast(
        device_type=device.type,
        dtype=AMP_DTYPE,
        enabled=True,
    )


def backward_and_step(loss, optimizer, scaler):
    """Backpropagate and perform at most one optimizer update.

    A GradScaler overflow lowers the scale and skips ``optimizer.step``.  The
    returned flag lets callers advance pruning or sparsity state only after a
    real optimizer update.
    """

    scale_before = float(scaler.get_scale())
    if not math.isfinite(scale_before) or scale_before <= 0.0:
        raise FloatingPointError(
            "GradScaler scale must remain finite and positive before backward; "
            f"got {scale_before!r}. Abort this run and restart it from scratch."
        )

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    scale_after = float(scaler.get_scale())
    if not math.isfinite(scale_after) or scale_after <= 0.0:
        raise FloatingPointError(
            "GradScaler scale became non-finite or non-positive after update; "
            f"{scale_before!r}->{scale_after!r}. The run is numerically invalid "
            "and must be restarted from scratch."
        )
    return OptimizerStepResult(
        succeeded=scale_after >= scale_before,
        scale_before=scale_before,
        scale_after=scale_after,
    )


def amp_metadata(device, requested, scaler, init_scale):
    """Return serializable metadata describing the precision policy."""

    enabled = amp_is_enabled(device, requested)
    return {
        "amp_requested": bool(requested),
        "amp_enabled": enabled,
        "training_autocast_dtype": "float16" if enabled else "float32",
        "master_parameter_dtype": "float32",
        "validation_test_dtype": "float32",
        "grad_scaler_initial_scale": float(init_scale) if enabled else None,
        "grad_scaler_current_scale": (
            float(scaler.get_scale()) if enabled else None
        ),
    }
