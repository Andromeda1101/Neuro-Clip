"""Multi-output ridge regression with a log-spaced lambda path.

The intercept is unpenalized: both sides are centered with training means.
When there are fewer trials than voxels the dual Gram matrix is used. Both
forms minimize ``||XW - Z||^2 + lambda ||W||^2`` after centering.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroclip.eval.retrieval import score_retrieval


@dataclass
class RidgeModel:
    weight: np.ndarray
    x_mean: np.ndarray
    z_mean: np.ndarray
    lam: float


def lambda_grid(start: float, stop: float, num: int) -> np.ndarray:
    if num < 1:
        raise ValueError("lambda grid must contain at least one value")
    if start <= 0 or stop <= 0:
        raise ValueError("lambda grid bounds must be positive")
    return np.logspace(np.log10(start), np.log10(stop), num=num).astype(np.float64)


def predict_ridge(model: RidgeModel, responses: np.ndarray) -> np.ndarray:
    centered = np.asarray(responses, dtype=np.float32) - model.x_mean.astype(np.float32)
    prediction = centered @ model.weight.astype(np.float32) + model.z_mean.astype(np.float32)
    return prediction.astype(np.float32, copy=False)


def resolve_device(device: str) -> str:
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def _factorize(x_tensor, z_tensor):
    """Shared eigendecomposition for the whole lambda grid."""
    import torch

    n_trials, n_voxels = x_tensor.shape
    primal = n_trials >= n_voxels
    if primal:
        gram = x_tensor.T @ x_tensor
        projected = x_tensor.T @ z_tensor
    else:
        gram = x_tensor @ x_tensor.T
        projected = z_tensor
    gram = 0.5 * (gram + gram.T)
    evals, evecs = torch.linalg.eigh(gram)
    return primal, evals.clamp_min(0), evecs, projected


def _weight_from_factors(x_tensor, primal, evals, evecs, projected, lam: float):
    coeff = (evecs.T @ projected) / (evals[:, None] + lam)
    if primal:
        return evecs @ coeff
    return x_tensor.T @ (evecs @ coeff)


def _ridge_weight(responses, targets, lam: float, device: str):
    import torch

    x_tensor = torch.as_tensor(responses, dtype=torch.float32, device=device)
    z_tensor = torch.as_tensor(targets, dtype=torch.float32, device=device)
    primal, evals, evecs, projected = _factorize(x_tensor, z_tensor)
    weight = _weight_from_factors(x_tensor, primal, evals, evecs, projected, lam)
    return weight.detach().cpu().numpy().astype(np.float32, copy=False)


def select_ridge(
    x_train: np.ndarray,
    z_train: np.ndarray,
    x_val: np.ndarray,
    z_val: np.ndarray,
    lambdas: np.ndarray,
    device: str = "cpu",
) -> tuple[RidgeModel, list[dict]]:
    """Fit one ridge model per lambda and keep the best validation model.

    The primary key is validation pairwise accuracy. Mean cosine breaks ties.
    """
    x_train = np.asarray(x_train, dtype=np.float32)
    z_train = np.asarray(z_train, dtype=np.float32)
    x_val = np.asarray(x_val, dtype=np.float32)
    z_val = np.asarray(z_val, dtype=np.float32)
    if x_train.ndim != 2 or z_train.ndim != 2:
        raise ValueError("training arrays must be 2-D")
    if x_train.shape[0] != z_train.shape[0]:
        raise ValueError("X and Z have different numbers of training rows")
    if not np.isfinite(x_train).all() or not np.isfinite(z_train).all():
        raise ValueError("training arrays contain non-finite values")

    device = resolve_device(device)
    x_mean = x_train.mean(axis=0).astype(np.float32)
    z_mean = z_train.mean(axis=0).astype(np.float32)
    x_centered = x_train - x_mean
    z_centered = z_train - z_mean

    import torch

    try:
        x_tensor = torch.as_tensor(x_centered, dtype=torch.float32, device=device)
        z_tensor = torch.as_tensor(z_centered, dtype=torch.float32, device=device)
        primal, evals, evecs, projected = _factorize(x_tensor, z_tensor)
    except RuntimeError as exc:
        if device != "cuda" or "out of memory" not in str(exc).lower():
            raise
        torch.cuda.empty_cache()
        device = "cpu"
        x_tensor = torch.as_tensor(x_centered, dtype=torch.float32, device=device)
        z_tensor = torch.as_tensor(z_centered, dtype=torch.float32, device=device)
        primal, evals, evecs, projected = _factorize(x_tensor, z_tensor)

    best_model: RidgeModel | None = None
    best_key: tuple[float, float] | None = None
    path: list[dict] = []
    for lam in np.asarray(lambdas, dtype=np.float64):
        weight = _weight_from_factors(x_tensor, primal, evals, evecs, projected, float(lam))
        weight_np = weight.detach().cpu().numpy().astype(np.float32, copy=False)
        model = RidgeModel(weight=weight_np, x_mean=x_mean, z_mean=z_mean, lam=float(lam))
        metrics = score_retrieval(predict_ridge(model, x_val), z_val)
        record = {
            "lambda": float(lam),
            "val_pairwise": metrics["pairwise"],
            "val_cosine_mean": metrics["cosine_mean"],
            "val_acc@1": metrics["acc@1"],
        }
        path.append(record)
        key = (metrics["pairwise"], metrics["cosine_mean"])
        if best_key is None or key > best_key:
            best_key = key
            best_model = model
    if best_model is None:
        raise RuntimeError("lambda grid produced no model")
    return best_model, path


def select_ridge_mse(
    x_train: np.ndarray,
    z_train: np.ndarray,
    x_val: np.ndarray,
    z_val: np.ndarray,
    lambdas: np.ndarray,
    device: str = "cpu",
) -> tuple[RidgeModel, list[dict]]:
    """Pick lambda by validation mean squared error. Smaller lambda breaks ties.

    Used for the stimulus-side residual map. The brain decoder still uses
    ``select_ridge``.
    """
    x_train = np.asarray(x_train, dtype=np.float32)
    z_train = np.asarray(z_train, dtype=np.float32)
    x_val = np.asarray(x_val, dtype=np.float32)
    z_val = np.asarray(z_val, dtype=np.float32)
    device = resolve_device(device)
    x_mean = x_train.mean(axis=0).astype(np.float32)
    z_mean = z_train.mean(axis=0).astype(np.float32)
    x_centered = x_train - x_mean
    z_centered = z_train - z_mean

    import torch

    try:
        x_tensor = torch.as_tensor(x_centered, dtype=torch.float32, device=device)
        z_tensor = torch.as_tensor(z_centered, dtype=torch.float32, device=device)
        primal, evals, evecs, projected = _factorize(x_tensor, z_tensor)
    except RuntimeError as exc:
        if device != "cuda" or "out of memory" not in str(exc).lower():
            raise
        torch.cuda.empty_cache()
        device = "cpu"
        x_tensor = torch.as_tensor(x_centered, dtype=torch.float32, device=device)
        z_tensor = torch.as_tensor(z_centered, dtype=torch.float32, device=device)
        primal, evals, evecs, projected = _factorize(x_tensor, z_tensor)

    best_model: RidgeModel | None = None
    best_key: tuple[float, float] | None = None
    path: list[dict] = []
    for lam in np.asarray(lambdas, dtype=np.float64):
        weight = _weight_from_factors(x_tensor, primal, evals, evecs, projected, float(lam))
        weight_np = weight.detach().cpu().numpy().astype(np.float32, copy=False)
        model = RidgeModel(weight=weight_np, x_mean=x_mean, z_mean=z_mean, lam=float(lam))
        residual = predict_ridge(model, x_val) - z_val
        mse = float(np.mean(residual**2))
        path.append({"lambda": float(lam), "val_mse": mse})
        key = (mse, float(lam))
        if best_key is None or key < best_key:
            best_key = key
            best_model = model
    if best_model is None:
        raise RuntimeError("lambda grid produced no model")
    return best_model, path
