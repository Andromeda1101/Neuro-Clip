"""Two-layer MLP used only by experiment 4."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroclip.eval.retrieval import score_retrieval


@dataclass
class ColumnScaler:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, responses: np.ndarray) -> np.ndarray:
        scaled = (np.asarray(responses, dtype=np.float32) - self.mean) / self.std
        return scaled.astype(np.float32, copy=False)


@dataclass
class MLPModel:
    state: dict
    scaler: ColumnScaler
    hidden_dim: int
    dropout: float
    in_dim: int
    out_dim: int


class MLPDecoder:
    """Placeholder class name exported for callers that want the architecture.

    The trainable module is built inside ``train_mlp`` so this file can be
    imported in environments that inspect the class without initializing CUDA.
    """

    def __new__(cls, in_dim: int, out_dim: int, hidden_dim: int, dropout: float):
        import torch
        from torch import nn

        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, out_dim),
                )

            def forward(self, inputs):
                return self.net(inputs)

        return _Net()


def _standardize_fit(responses: np.ndarray, eps: float = 1e-6) -> ColumnScaler:
    values = np.asarray(responses, dtype=np.float32)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std = np.where(std < eps, 1.0, std).astype(np.float32)
    return ColumnScaler(mean=mean.astype(np.float32), std=std)


def predict_mlp(model: MLPModel, responses: np.ndarray, device: str) -> np.ndarray:
    import torch

    module = MLPDecoder(model.in_dim, model.out_dim, model.hidden_dim, model.dropout)
    module.load_state_dict(model.state)
    module.to(device)
    module.eval()
    inputs = torch.as_tensor(model.scaler.transform(responses), dtype=torch.float32, device=device)
    with torch.no_grad():
        prediction = module(inputs).detach().cpu().numpy()
    return prediction.astype(np.float32, copy=False)


def train_mlp(
    x_train: np.ndarray,
    z_train: np.ndarray,
    x_val: np.ndarray,
    z_val: np.ndarray,
    hidden_dim: int,
    dropout: float = 0.5,
    weight_decay: float = 1e-4,
    lr: float = 1e-3,
    max_epochs: int = 100,
    patience: int = 10,
    batch_size: int = 256,
    device: str = "cpu",
    seed: int = 0,
) -> tuple[MLPModel, dict]:
    """Train one MLP. Early stopping watches validation mean cosine."""
    import torch
    from torch import nn

    from neuroclip.models.ridge import resolve_device
    from neuroclip.utils.seed import set_seed

    set_seed(seed)
    device = resolve_device(device)
    scaler = _standardize_fit(x_train)
    x_fit = scaler.transform(x_train)
    z_fit = np.asarray(z_train, dtype=np.float32)
    module = MLPDecoder(x_fit.shape[1], z_fit.shape[1], hidden_dim, dropout).to(device)
    optimizer = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    best_state = None
    best_cosine = -np.inf
    stale = 0
    history: list[dict] = []
    n_train = x_fit.shape[0]
    for epoch in range(max_epochs):
        module.train()
        order = np.random.default_rng(seed + epoch).permutation(n_train)
        total = 0.0
        seen = 0
        for start in range(0, n_train, batch_size):
            batch = order[start : start + batch_size]
            inputs = torch.as_tensor(x_fit[batch], dtype=torch.float32, device=device)
            targets = torch.as_tensor(z_fit[batch], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(module(inputs), targets)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * batch.size
            seen += batch.size
        candidate = MLPModel(
            state={key: value.detach().cpu().clone() for key, value in module.state_dict().items()},
            scaler=scaler,
            hidden_dim=hidden_dim,
            dropout=dropout,
            in_dim=x_fit.shape[1],
            out_dim=z_fit.shape[1],
        )
        val_metrics = score_retrieval(predict_mlp(candidate, x_val, device), z_val)
        history.append(
            {
                "epoch": epoch,
                "train_mse": total / max(seen, 1),
                "val_cosine_mean": val_metrics["cosine_mean"],
                "val_pairwise": val_metrics["pairwise"],
            }
        )
        if val_metrics["cosine_mean"] > best_cosine:
            best_cosine = val_metrics["cosine_mean"]
            best_state = candidate.state
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("MLP training produced no checkpoint")
    model = MLPModel(
        state=best_state,
        scaler=scaler,
        hidden_dim=hidden_dim,
        dropout=dropout,
        in_dim=x_fit.shape[1],
        out_dim=z_fit.shape[1],
    )
    val_metrics = score_retrieval(predict_mlp(model, x_val, device), z_val)
    info = {
        "hidden_dim": hidden_dim,
        "epochs_ran": len(history),
        "val_pairwise": val_metrics["pairwise"],
        "val_cosine_mean": val_metrics["cosine_mean"],
        "history": history,
    }
    return model, info


def select_mlp(
    x_train: np.ndarray,
    z_train: np.ndarray,
    x_val: np.ndarray,
    z_val: np.ndarray,
    hidden_dims: list[int],
    device: str = "cpu",
    seed: int = 0,
    **train_kwargs,
) -> tuple[MLPModel, dict]:
    """Train each hidden size and keep the best validation pairwise model."""
    best_model = None
    best_info = None
    best_key = None
    tried = []
    for hidden_dim in hidden_dims:
        model, info = train_mlp(
            x_train,
            z_train,
            x_val,
            z_val,
            hidden_dim=int(hidden_dim),
            device=device,
            seed=seed,
            **train_kwargs,
        )
        tried.append(
            {
                "hidden_dim": info["hidden_dim"],
                "val_pairwise": info["val_pairwise"],
                "val_cosine_mean": info["val_cosine_mean"],
                "epochs_ran": info["epochs_ran"],
            }
        )
        key = (info["val_pairwise"], info["val_cosine_mean"])
        if best_key is None or key > best_key:
            best_key = key
            best_model = model
            best_info = info
    if best_model is None or best_info is None:
        raise ValueError("hidden_dims is empty")
    best_info = dict(best_info)
    best_info.pop("history", None)
    best_info["candidates"] = tried
    return best_model, best_info
