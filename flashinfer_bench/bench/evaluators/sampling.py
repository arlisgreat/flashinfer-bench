"""Evaluator for sampling operations with statistical validation."""

import sys
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from typing_extensions import override

from flashinfer_bench.bench.config import BenchmarkConfig
from flashinfer_bench.bench.runner.runner import BaselineHandle, DeviceBaseline
from flashinfer_bench.bench.timing import time_runnable
from flashinfer_bench.bench.utils import (
    compute_error_stats,
    gen_inputs,
    load_safetensors,
    make_eval,
)
from flashinfer_bench.compile import BuilderRegistry, Runnable
from flashinfer_bench.data import Correctness, Definition, Evaluation, EvaluationStatus, Workload

from .default import DefaultEvaluator
from .utils import allocate_outputs, normalize_result


def _get_input_by_name(definition: Definition, inputs: List[Any], name: str) -> Any:
    """Get input value by name from inputs list using definition order."""
    input_names = list(definition.inputs.keys())
    if name not in input_names:
        raise KeyError(f"Input '{name}' not found in definition")
    return inputs[input_names.index(name)]


def _get_inputs_by_names(
    definition: Definition, inputs: List[Any], names: List[str]
) -> Dict[str, Any]:
    """Get multiple inputs by name as a dict for convenience."""
    input_names = list(definition.inputs.keys())
    return {name: inputs[input_names.index(name)] for name in names if name in input_names}


class SamplingEvaluator(DefaultEvaluator):

    @override
    @classmethod
    def can_evaluate(cls, definition: Definition) -> bool:
        return is_sampling_op(definition)

    @override
    @classmethod
    def build_baseline(
        cls,
        definition: Definition,
        workload: Workload,
        cfg: BenchmarkConfig,
        device: str,
        trace_set_root: Optional[Path] = None,
    ) -> DeviceBaseline:
        ref_runnable = BuilderRegistry.get_instance().build_reference(definition)
        loaded_safe_tensors = (
            load_safetensors(definition, workload, trace_set_root)
            if any(d.type == "safetensors" for d in workload.inputs.values())
            else {}
        )

        inputs: List[List[Any]] = []
        outputs: List[List[torch.Tensor]] = []

        inp = gen_inputs(definition, workload, device=device, safe_tensors=loaded_safe_tensors)
        inputs.append(inp)

        thresholding_method = _detect_thresholding_method(definition)
        probs = _get_input_by_name(definition, inp, "probs")
        params = _get_inputs_by_names(definition, inp, ["top_k", "top_p"])
        valid_mask = _compute_valid_sampling_mask(probs, thresholding_method, params)

        masked_probs = probs * valid_mask.float()
        expected_probs = masked_probs / masked_probs.sum(dim=-1, keepdim=True)

        # Store expected_probs as first (and only) tensor in the list
        outputs.append([expected_probs])

        # Reference is always value-returning style
        if cfg.profile_baseline:
            latencies: List[float] = []
            for inp in inputs:
                ms = time_runnable(ref_runnable, inp, cfg.warmup_runs, cfg.iterations, device)
                latencies.append(ms)

            mean_latency_ms = sum(latencies) / float(len(latencies))
        else:
            mean_latency_ms = 0.0

        handle = BaselineHandle(uuid.uuid4().hex)

        return DeviceBaseline(
            handle=handle,
            definition=definition,
            device=device,
            inputs=inputs,
            outputs=outputs,
            mean_latency_ms=mean_latency_ms,
        )

    @override
    @classmethod
    def check_correctness(
        cls,
        definition: Definition,
        sol_runnable: Runnable,
        inputs: List[List[Any]],
        ref_outputs: List[List[torch.Tensor]],
        cfg: BenchmarkConfig,
        log_path: str,
        device: str,
    ) -> Tuple[Optional[Correctness], Optional[Evaluation]]:
        # expected_probs is stored as the first tensor in ref_outputs[0]
        expected_probs = ref_outputs[0][0]
        vocab_size = expected_probs.shape[-1]

        inp = inputs[0]
        probs = _get_input_by_name(definition, inp, "probs")
        params = _get_inputs_by_names(definition, inp, ["top_k", "top_p"])
        is_dps = sol_runnable.metadata.destination_passing_style

        # Compute valid sampling mask based on thresholding
        thresholding_method = _detect_thresholding_method(definition)
        valid_mask = None
        top_p_rank_ctx = None
        top_p_eps = 5e-2
        if thresholding_method == "top_p":
            if "top_p" not in params:
                raise ValueError("top_p parameter required for top_p sampling definition")
            top_p_rank_ctx = _build_top_p_rank_context(probs, params["top_p"])
        else:
            valid_mask = _compute_valid_sampling_mask(probs, thresholding_method, params)

        # Validate correct sampling token set
        for _ in range(cfg.sampling_validation_trials):
            try:
                if is_dps:
                    out = allocate_outputs(definition, inp, device)
                    with torch.no_grad():
                        sol_runnable(*inp, *out)
                    torch.cuda.synchronize(device)
                else:
                    with torch.no_grad():
                        result = sol_runnable(*inp)
                    torch.cuda.synchronize(device)
                    out = normalize_result(definition, result, device)
            except Exception:
                traceback.print_exc()
                return None, make_eval(
                    status=EvaluationStatus.RUNTIME_ERROR, device=device, log_path=log_path
                )

            # Get samples tensor (first output based on definition order)
            samples = out[0]

            # Check vocabulary range
            if (samples < 0).any() or (samples >= vocab_size).any():
                invalid_samples = samples[(samples < 0) | (samples >= vocab_size)]
                correctness = Correctness(
                    max_relative_error=float("inf"), max_absolute_error=float("inf")
                )
                message = (
                    f"Samples {invalid_samples.tolist()} out of vocabulary range [0, {vocab_size})"
                )
                print(message, file=sys.stderr)
                return correctness, make_eval(
                    status=EvaluationStatus.INCORRECT_NUMERICAL,
                    device=device,
                    log_path=log_path,
                    correctness=correctness,
                )

            # Validate thresholding - check samples are within valid mask
            if samples.dim() == 0:
                samples_flat = samples.unsqueeze(0).to(device=probs.device, dtype=torch.long)
            else:
                samples_flat = samples.flatten().to(device=probs.device, dtype=torch.long)

            batch_size = expected_probs.shape[0]
            sample_batch_idx = (
                torch.arange(samples_flat.numel(), device=samples_flat.device, dtype=torch.long)
                % batch_size
            )

            if thresholding_method == "top_p":
                assert top_p_rank_ctx is not None
                sample_rank = top_p_rank_ctx["inv_rank"][sample_batch_idx, samples_flat]
                sample_cumsum = top_p_rank_ctx["cumsum"][sample_batch_idx, sample_rank]
                top_p_value = top_p_rank_ctx["top_p"][sample_batch_idx]
                k = top_p_rank_ctx["k"][sample_batch_idx]
                valid = (sample_rank <= k) | (sample_cumsum <= (top_p_value + top_p_eps))
            else:
                assert valid_mask is not None
                valid = valid_mask[sample_batch_idx, samples_flat]

            if not bool(valid.all().item()):
                first_bad_idx = int((~valid).nonzero(as_tuple=False)[0].item())
                bad_batch_idx = int(sample_batch_idx[first_bad_idx].item())
                bad_sample_idx = int(samples_flat[first_bad_idx].item())
                correctness = Correctness(
                    max_relative_error=float("inf"), max_absolute_error=float("inf")
                )
                message = (
                    f"Sample {bad_sample_idx} is outside valid {thresholding_method} mask "
                    f"for batch {bad_batch_idx}"
                )
                print(message, file=sys.stderr)
                return correctness, make_eval(
                    status=EvaluationStatus.INCORRECT_NUMERICAL,
                    device=device,
                    log_path=log_path,
                    correctness=correctness,
                )

        try:
            sol_freqs = _sample_token_distributions(
                sol_runnable, inp, device, definition, num_trials=500000
            )
            torch.cuda.synchronize(device)
        except Exception:
            traceback.print_exc()
            return None, make_eval(
                status=EvaluationStatus.RUNTIME_ERROR, device=device, log_path=log_path
            )

        batch_size = expected_probs.shape[0]
        tvds = []
        max_abs_errors = []
        max_rel_errors = []

        for i in range(batch_size):
            tvd_i = 0.5 * torch.sum(torch.abs(sol_freqs[i] - expected_probs[i])).item()
            tvds.append(tvd_i)

            max_abs_i, max_rel_i, _, _ = compute_error_stats(sol_freqs[i], expected_probs[i], cfg)
            max_abs_errors.append(max_abs_i)
            max_rel_errors.append(max_rel_i)

        # Use the worst (max) TVD and errors across all batch elements
        max_tvd = max(tvds)
        max_abs = max(max_abs_errors)
        max_rel = max(max_rel_errors)

        numerical_incorrect = max_tvd > cfg.sampling_tvd_threshold
        correctness = Correctness(
            max_relative_error=max_rel,
            max_absolute_error=max_abs,
            extra={"tvd": max_tvd, "tvds_per_batch": tvds},
        )
        if numerical_incorrect:
            return correctness, make_eval(
                status=EvaluationStatus.INCORRECT_NUMERICAL,
                device=device,
                log_path=log_path,
                correctness=correctness,
            )

        return correctness, None


def is_sampling_op(definition: Definition) -> bool:
    return getattr(definition, "op_type", None) == "sampling"


def _detect_thresholding_method(definition: Definition) -> str:
    name = definition.name.lower()
    if "top_k_top_p" in name:
        return "top_k_top_p"
    elif "top_k" in name:
        return "top_k"
    elif "top_p" in name:
        return "top_p"
    else:
        return "none"  # no thresholding


def _compute_valid_sampling_mask(
    probs: torch.Tensor, method: str, params: Dict[str, Any], eps: float = 5e-2
) -> torch.Tensor:
    """
    For tie-breaking in top_k (allows any token with prob >= k-th largest)
    and numerical precision in top_p (allows tokens within eps of nucleus boundary).
    """
    if probs.dim() == 1:
        probs = probs.unsqueeze(0)

    batch_size, vocab_size = probs.shape
    device = probs.device

    if method == "none":
        return torch.ones((batch_size, vocab_size), dtype=torch.bool, device=device)

    mask = torch.ones((batch_size, vocab_size), dtype=torch.bool, device=device)

    if method in ["top_k", "top_k_top_p"]:
        if "top_k" not in params:
            raise ValueError(f"top_k parameter required for {method} but not found")

        top_k_param = params["top_k"]
        top_k = top_k_param.to(device=device, dtype=torch.long).flatten()
        if top_k.numel() == 1 and batch_size > 1:
            top_k = top_k.repeat(batch_size)
        if top_k.numel() != batch_size:
            raise ValueError(
                f"top_k shape mismatch: expected {batch_size} values, got {top_k.numel()}"
            )

        active_rows = (top_k > 0) & (top_k < vocab_size)
        if active_rows.any():
            active_probs = probs[active_rows]
            sorted_probs, _ = torch.sort(active_probs, descending=True, dim=-1)
            k_active = top_k[active_rows]
            pivot = sorted_probs.gather(1, (k_active - 1).unsqueeze(-1)).squeeze(-1)
            mask[active_rows] = mask[active_rows] & (
                active_probs >= pivot.unsqueeze(-1)
            )  # tie-breaking handling

    # Apply top_p mask with epsilon tolerance
    if method in ["top_p", "top_k_top_p"]:
        if "top_p" not in params:
            raise ValueError(f"top_p parameter required for {method} but not found")

        top_p_param = params["top_p"]
        top_p = top_p_param.to(device=device, dtype=probs.dtype).flatten()
        if top_p.numel() == 1 and batch_size > 1:
            top_p = top_p.repeat(batch_size)
        if top_p.numel() != batch_size:
            raise ValueError(
                f"top_p shape mismatch: expected {batch_size} values, got {top_p.numel()}"
            )

        # Degenerate p<=0 behaves like argmax-only sampling.
        non_positive_rows = top_p <= 0
        if non_positive_rows.any():
            argmax_idx = torch.argmax(probs[non_positive_rows], dim=-1, keepdim=True)
            argmax_mask = torch.zeros(
                (int(non_positive_rows.sum().item()), vocab_size), dtype=torch.bool, device=device
            )
            argmax_mask.scatter_(1, argmax_idx, True)
            mask[non_positive_rows] = mask[non_positive_rows] & argmax_mask

        active_rows = (top_p > 0) & (top_p < 1)
        if active_rows.any():
            active_probs = probs[active_rows]
            active_top_p = top_p[active_rows].unsqueeze(-1)
            sorted_probs, sorted_indices = torch.sort(active_probs, descending=True, dim=-1)
            cumsum = torch.cumsum(sorted_probs, dim=-1)

            # Keep all tokens in the strict nucleus definition used by
            # definition references: include the first token that crosses p.
            strict_mask = cumsum <= active_top_p
            crossing = cumsum > active_top_p
            first_crossing_idx = torch.argmax(crossing.to(torch.int32), dim=-1, keepdim=True)
            has_crossing = crossing.any(dim=-1, keepdim=True)
            if has_crossing.any():
                strict_mask.scatter_(1, first_crossing_idx, has_crossing)

            # Also allow a small numerical tolerance around the boundary.
            tol_mask = cumsum <= (active_top_p + eps)
            nucleus_mask = strict_mask | tol_mask

            # Fall back to the top token if numerical issues removed all tokens.
            empty_rows = ~nucleus_mask.any(dim=-1)
            if empty_rows.any():
                nucleus_mask[empty_rows, 0] = True

            p_mask = torch.zeros_like(active_probs, dtype=torch.bool, device=device)
            p_mask.scatter_(1, sorted_indices, nucleus_mask)
            mask[active_rows] = mask[active_rows] & p_mask

    return mask


def _build_top_p_rank_context(probs: torch.Tensor, top_p: torch.Tensor) -> Dict[str, torch.Tensor]:
    if probs.dim() == 1:
        probs = probs.unsqueeze(0)

    batch_size, vocab_size = probs.shape
    top_p = top_p.to(device=probs.device, dtype=probs.dtype).flatten()
    if top_p.numel() == 1 and batch_size > 1:
        top_p = top_p.repeat(batch_size)
    if top_p.numel() != batch_size:
        raise ValueError(f"top_p shape mismatch: expected {batch_size} values, got {top_p.numel()}")

    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
    cumsum = torch.cumsum(sorted_probs, dim=-1)

    crossing = cumsum >= top_p.unsqueeze(-1)
    has_crossing = crossing.any(dim=-1)
    first_crossing = torch.argmax(crossing.to(torch.int32), dim=-1)

    k = torch.where(has_crossing, first_crossing, torch.full_like(first_crossing, vocab_size - 1))
    k = torch.where(top_p <= 0, torch.zeros_like(k), k)
    k = torch.where(top_p >= 1, torch.full_like(k, vocab_size - 1), k)

    inv_rank = torch.empty_like(sorted_indices)
    ranks = (
        torch.arange(vocab_size, device=probs.device, dtype=sorted_indices.dtype)
        .unsqueeze(0)
        .expand_as(sorted_indices)
    )
    inv_rank.scatter_(1, sorted_indices, ranks)

    return {
        "inv_rank": inv_rank.to(torch.long),
        "k": k.to(torch.long),
        "cumsum": cumsum,
        "top_p": top_p,
    }


def _sample_token_distributions(
    runnable: Runnable,
    inputs: List[Any],
    device: str,
    definition: Definition,
    num_trials: int = 500000,
) -> torch.Tensor:
    probs = _get_input_by_name(definition, inputs, "probs")
    original_batch_size = probs.shape[0] if probs.dim() > 1 else 1
    vocab_size = probs.shape[-1]
    is_dps = runnable.metadata.destination_passing_style

    # Repeat entire input batch to fill up to target_batch_size for efficient sampling
    target_batch_size = 10000
    repeat_count = max(1, target_batch_size // original_batch_size)
    actual_batch_size = repeat_count * original_batch_size

    input_names = list(definition.inputs.keys())
    padded_inputs: List[Any] = []
    for name, value in zip(input_names, inputs):
        if isinstance(value, torch.Tensor) and value.dim() > 0:
            if name == "probs":
                # For probs, repeat the entire batch
                if value.dim() == 1:
                    value = value.unsqueeze(0)
                # Repeat the entire batch repeat_count times
                padded_value = value.repeat(repeat_count, *([1] * (value.dim() - 1)))
            elif name in ["top_k", "top_p"]:
                # For sampling parameters, repeat the entire batch
                if value.dim() == 0:
                    padded_value = value.unsqueeze(0).repeat(actual_batch_size)
                else:
                    padded_value = value.repeat(repeat_count)
            else:
                # For other tensors, repeat entire batch along batch dimension
                if value.dim() == 0:
                    padded_value = value.unsqueeze(0).repeat(actual_batch_size)
                else:
                    padded_value = value.repeat(repeat_count, *([1] * (value.dim() - 1)))
            padded_inputs.append(padded_value)
        else:
            # For non-tensor inputs, keep as is
            padded_inputs.append(value)

    counters = torch.zeros(
        (original_batch_size, vocab_size), dtype=torch.int64, device=torch.device(device)
    )
    samples_per_batch = torch.zeros(
        (original_batch_size,), dtype=torch.int64, device=torch.device(device)
    )

    trials_needed = (num_trials + repeat_count - 1) // repeat_count
    cached_batch_idx = None

    for _ in range(trials_needed):
        if is_dps:
            out = allocate_outputs(definition, padded_inputs, device)
            with torch.no_grad():
                runnable(*padded_inputs, *out)
        else:
            with torch.no_grad():
                result = runnable(*padded_inputs)
            out = normalize_result(definition, result, device)

        # Get samples tensor (first output based on definition order)
        samples = out[0]

        samples_flat = samples.flatten().to(device=counters.device, dtype=torch.long)
        if samples_flat.numel() == 0:
            continue

        if (
            cached_batch_idx is None
            or cached_batch_idx.numel() != samples_flat.numel()
            or cached_batch_idx.device != samples_flat.device
        ):
            cached_batch_idx = (
                torch.arange(samples_flat.numel(), device=samples_flat.device, dtype=torch.long)
                % original_batch_size
            )
        batch_idx = cached_batch_idx

        valid = (samples_flat >= 0) & (samples_flat < vocab_size)
        if not bool(valid.all().item()):
            samples_flat = samples_flat[valid]
            batch_idx = batch_idx[valid]
            if samples_flat.numel() == 0:
                continue

        linear_idx = batch_idx * vocab_size + samples_flat
        counters.view(-1).scatter_add_(0, linear_idx, torch.ones_like(linear_idx, dtype=torch.int64))
        samples_per_batch.scatter_add_(
            0, batch_idx, torch.ones_like(batch_idx, dtype=torch.int64)
        )

    # [batch_size, vocab_size]
    denom = samples_per_batch.clamp_min(1).to(torch.float32).unsqueeze(-1)
    frequencies = counters.float() / denom
    return frequencies
