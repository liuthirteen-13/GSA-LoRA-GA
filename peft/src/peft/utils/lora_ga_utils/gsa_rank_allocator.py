import json
import math
import os
from typing import Any, Dict, Iterable, Mapping, Optional

import torch


def _as_target_set(target_modules: Optional[Iterable[str]]) -> Optional[set[str]]:
    if target_modules is None:
        return None
    if isinstance(target_modules, str):
        return {target_modules}
    return set(target_modules)


def _matches_target(name: str, target_modules: Optional[set[str]]) -> bool:
    if target_modules is None:
        return True
    leaf_name = name.split(".")[-1]
    return leaf_name in target_modules or name in target_modules


def _safe_int(value: float, minimum: int = 1) -> int:
    return max(minimum, int(round(value)))


def _alpha_for_rank(rank: int, base_rank: int, base_alpha: int, strategy: str) -> int:
    if strategy == "constant":
        return base_alpha
    if strategy == "proportional":
        return _safe_int(base_alpha * rank / base_rank)
    if strategy == "sqrt":
        return _safe_int(base_alpha * math.sqrt(rank / base_rank))
    raise ValueError(f"Unknown alpha strategy: {strategy}")


def _svd_device(device: Optional[str]) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _compute_layer_spectrum(
    grad: torch.Tensor,
    max_rank: int,
    svd_niter: int,
    device: torch.device,
) -> Dict[str, Any]:
    if grad.ndim != 2:
        raise ValueError("Gradient spectrum rank allocation only supports 2D tensors.")

    grad_float = grad.detach().to(device=device, dtype=torch.float32)
    frob_sq = torch.sum(grad_float * grad_float).item()
    if frob_sq <= 0:
        singular_values = torch.zeros(0)
    else:
        q = min(4 * max_rank, min(grad_float.shape))
        _, singular_values, _ = torch.svd_lowrank(grad_float, q=q, niter=svd_niter)
        singular_values = singular_values.detach().cpu()

    del grad_float
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "shape": [int(grad.shape[0]), int(grad.shape[1])],
        "rank_cost": int(grad.shape[0] + grad.shape[1]),
        "frob_sq": float(frob_sq),
        "singular_values": [float(v) for v in singular_values],
    }


def compute_gradient_spectra(
    named_grad: Mapping[str, torch.Tensor],
    max_rank: int,
    target_modules: Optional[Iterable[str]] = None,
    svd_niter: int = 4,
    svd_device: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Compute per-layer gradient spectra for LoRA-GA rank allocation.

    The denominator for energy coverage is the full gradient Frobenius norm,
    because sum_i sigma_i^2 equals ||G||_F^2. Only the top singular values
    needed by the allocation policy are approximated with svd_lowrank.
    """
    target_set = _as_target_set(target_modules)
    device = _svd_device(svd_device)
    spectra = {}
    for name, grad in named_grad.items():
        if not isinstance(grad, torch.Tensor) or grad.ndim != 2:
            continue
        if not _matches_target(name, target_set):
            continue
        spectra[name] = _compute_layer_spectrum(
            grad=grad,
            max_rank=max_rank,
            svd_niter=svd_niter,
            device=device,
        )
    if not spectra:
        raise ValueError("No 2D target gradients were found for GSA rank allocation.")
    return spectra


def _captured_energy(layer_info: Mapping[str, Any], rank: int, use_loraga_pairs: bool = True) -> float:
    singular_values = layer_info["singular_values"]
    if not singular_values or layer_info["frob_sq"] <= 0:
        return 0.0
    used = 2 * rank if use_loraga_pairs else rank
    energy = sum(v * v for v in singular_values[:used])
    return float(energy / layer_info["frob_sq"])


def allocate_rank_pattern_threshold(
    named_grad: Mapping[str, torch.Tensor],
    base_rank: int,
    base_alpha: int,
    min_rank: int,
    max_rank: int,
    threshold: float,
    target_modules: Optional[Iterable[str]] = None,
    alpha_strategy: str = "constant",
    svd_niter: int = 4,
    svd_device: Optional[str] = None,
) -> Dict[str, Any]:
    """Allocate rank by requiring each layer to reach a gradient-energy threshold."""
    spectra = compute_gradient_spectra(
        named_grad=named_grad,
        max_rank=max_rank,
        target_modules=target_modules,
        svd_niter=svd_niter,
        svd_device=svd_device,
    )
    rank_pattern = {}
    for name, layer_info in spectra.items():
        selected_rank = max_rank
        for rank in range(min_rank, max_rank + 1):
            if _captured_energy(layer_info, rank) >= threshold:
                selected_rank = rank
                break
        rank_pattern[name] = selected_rank

    return _build_result(
        method="threshold",
        rank_pattern=rank_pattern,
        spectra=spectra,
        base_rank=base_rank,
        base_alpha=base_alpha,
        alpha_strategy=alpha_strategy,
        target_budget=None,
        threshold=threshold,
    )


def _next_rank_gain(layer_info: Mapping[str, Any], current_rank: int) -> float:
    singular_values = layer_info["singular_values"]
    first_idx = 2 * current_rank
    second_idx = first_idx + 1
    gain = 0.0
    if first_idx < len(singular_values):
        gain += singular_values[first_idx] ** 2
    if second_idx < len(singular_values):
        gain += singular_values[second_idx] ** 2
    return float(gain)


def allocate_rank_pattern_budget(
    named_grad: Mapping[str, torch.Tensor],
    base_rank: int,
    base_alpha: int,
    min_rank: int,
    max_rank: int,
    target_modules: Optional[Iterable[str]] = None,
    alpha_strategy: str = "constant",
    cost_aware: bool = True,
    svd_niter: int = 4,
    svd_device: Optional[str] = None,
) -> Dict[str, Any]:
    """Allocate ranks greedily under the same parameter budget as fixed-r LoRA-GA."""
    spectra = compute_gradient_spectra(
        named_grad=named_grad,
        max_rank=max_rank,
        target_modules=target_modules,
        svd_niter=svd_niter,
        svd_device=svd_device,
    )
    target_budget = sum(base_rank * info["rank_cost"] for info in spectra.values())
    rank_pattern = {name: min_rank for name in spectra}
    current_budget = sum(min_rank * info["rank_cost"] for info in spectra.values())
    if current_budget > target_budget:
        raise ValueError("Minimum rank budget is larger than the fixed-r baseline budget.")

    while True:
        best_name = None
        best_score = -1.0
        best_cost = None
        for name, layer_info in spectra.items():
            rank = rank_pattern[name]
            if rank >= max_rank:
                continue
            cost = layer_info["rank_cost"]
            if current_budget + cost > target_budget:
                continue
            gain = _next_rank_gain(layer_info, rank)
            score = gain / cost if cost_aware else gain
            if score > best_score:
                best_name = name
                best_score = score
                best_cost = cost
        if best_name is None:
            break
        rank_pattern[best_name] += 1
        current_budget += best_cost

    return _build_result(
        method="budget",
        rank_pattern=rank_pattern,
        spectra=spectra,
        base_rank=base_rank,
        base_alpha=base_alpha,
        alpha_strategy=alpha_strategy,
        target_budget=target_budget,
        threshold=None,
        actual_budget=current_budget,
        cost_aware=cost_aware,
    )


def _build_result(
    method: str,
    rank_pattern: Mapping[str, int],
    spectra: Mapping[str, Mapping[str, Any]],
    base_rank: int,
    base_alpha: int,
    alpha_strategy: str,
    target_budget: Optional[int],
    threshold: Optional[float],
    actual_budget: Optional[int] = None,
    cost_aware: Optional[bool] = None,
) -> Dict[str, Any]:
    alpha_pattern = {
        name: _alpha_for_rank(rank, base_rank, base_alpha, alpha_strategy)
        for name, rank in rank_pattern.items()
    }
    if actual_budget is None:
        actual_budget = sum(rank * spectra[name]["rank_cost"] for name, rank in rank_pattern.items())
    fixed_budget = sum(base_rank * info["rank_cost"] for info in spectra.values())
    coverage = {
        name: _captured_energy(spectra[name], rank)
        for name, rank in rank_pattern.items()
    }
    ranks = list(rank_pattern.values())
    summary = {
        "method": method,
        "num_layers": len(rank_pattern),
        "base_rank": base_rank,
        "base_alpha": base_alpha,
        "alpha_strategy": alpha_strategy,
        "min_allocated_rank": min(ranks),
        "max_allocated_rank": max(ranks),
        "avg_allocated_rank": sum(ranks) / len(ranks),
        "fixed_rank_budget": fixed_budget,
        "target_budget": target_budget if target_budget is not None else fixed_budget,
        "actual_budget": actual_budget,
        "budget_ratio_vs_fixed": actual_budget / fixed_budget if fixed_budget else 0.0,
        "mean_gradient_energy_coverage": sum(coverage.values()) / len(coverage),
    }
    if threshold is not None:
        summary["threshold"] = threshold
    if cost_aware is not None:
        summary["cost_aware"] = cost_aware

    serializable_spectra = {}
    for name, info in spectra.items():
        serializable_spectra[name] = {
            "shape": info["shape"],
            "rank_cost": info["rank_cost"],
            "frob_sq": info["frob_sq"],
            "singular_values": info["singular_values"],
            "allocated_rank": rank_pattern[name],
            "allocated_alpha": alpha_pattern[name],
            "allocated_energy_coverage": coverage[name],
        }

    return {
        "rank_pattern": dict(rank_pattern),
        "alpha_pattern": alpha_pattern,
        "summary": summary,
        "spectra": serializable_spectra,
    }


def save_rank_allocation(allocation: Mapping[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(allocation, f, indent=2, sort_keys=True)

