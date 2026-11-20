"""Ridge recovers a known linear map and collapses after the labels are shuffled."""

from pathlib import Path

import numpy as np
import yaml

from neuroclip.experiments.run import run_experiment
from neuroclip.models.mlp import train_mlp
from neuroclip.models.ridge import _ridge_weight, predict_ridge, select_ridge
from neuroclip.eval.retrieval import score_retrieval
from neuroclip.eval.stats import shuffle_rows


def _center(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    return array - array.mean(axis=0)


def _reference_weight(responses: np.ndarray, targets: np.ndarray, lam: float) -> np.ndarray:
    gram = responses.T @ responses + lam * np.eye(responses.shape[1], dtype=np.float32)
    return np.linalg.solve(gram, responses.T @ targets)


def test_primal_and_dual_match_the_normal_equation():
    rng = np.random.default_rng(0)
    primal_x = _center(rng.normal(size=(40, 12)).astype(np.float32))
    primal_z = _center(rng.normal(size=(40, 5)).astype(np.float32))
    primal = _ridge_weight(primal_x, primal_z, 3.5, "cpu")
    assert np.allclose(primal, _reference_weight(primal_x, primal_z, 3.5), atol=1e-3, rtol=1e-3)

    dual_x = _center(rng.normal(size=(18, 40)).astype(np.float32))
    dual_z = _center(rng.normal(size=(18, 4)).astype(np.float32))
    dual = _ridge_weight(dual_x, dual_z, 2.0, "cpu")
    assert dual.shape == (40, 4)
    assert np.allclose(dual, _reference_weight(dual_x, dual_z, 2.0), atol=1e-3, rtol=1e-3)


def _linear_problem(seed: int, n_train: int, n_val: int, n_test: int, n_voxels: int, n_dim: int, noise: float):
    rng = np.random.default_rng(seed)
    n_rows = n_train + n_val + n_test
    responses = rng.normal(size=(n_rows, n_voxels)).astype(np.float32)
    weight = rng.normal(size=(n_voxels, n_dim)).astype(np.float32) / np.sqrt(n_voxels)
    bias = rng.normal(size=(n_dim,)).astype(np.float32)
    targets = responses @ weight + bias
    if noise:
        targets = targets + noise * rng.normal(size=targets.shape).astype(np.float32)
    return (
        responses[:n_train],
        targets[:n_train],
        responses[n_train : n_train + n_val],
        targets[n_train : n_train + n_val],
        responses[n_train + n_val :],
        targets[n_train + n_val :],
    )


def test_ridge_recovers_linear_map_and_shuffle_returns_to_chance():
    train_x, train_z, val_x, val_z, test_x, test_z = _linear_problem(
        seed=1, n_train=180, n_val=40, n_test=80, n_voxels=15, n_dim=6, noise=0.01
    )
    lambdas = np.logspace(-3, 3, 8)
    model, _ = select_ridge(train_x, train_z, val_x, val_z, lambdas, device="cpu")
    recovered = score_retrieval(predict_ridge(model, test_x), test_z)
    assert recovered["cosine_mean"] > 0.95
    assert recovered["acc@1"] > 0.8

    shuffled = shuffle_rows(train_z, seed=4)
    null_model, _ = select_ridge(train_x, shuffled, val_x, val_z, lambdas, device="cpu")
    null_scores = score_retrieval(predict_ridge(null_model, test_x), test_z)
    assert null_scores["pairwise"] < 0.65
    assert null_scores["acc@1"] < 0.2
    assert null_scores["acc@1"] < recovered["acc@1"]


def test_dual_form_recovers_a_sparse_voxel_map():
    rng = np.random.default_rng(2)
    n_train, n_val, n_test, n_voxels, n_dim = 36, 16, 24, 70, 4
    responses = rng.normal(size=(n_train + n_val + n_test, n_voxels)).astype(np.float32)
    weight = np.zeros((n_voxels, n_dim), dtype=np.float32)
    weight[:6] = rng.normal(size=(6, n_dim)).astype(np.float32)
    targets = responses @ weight
    model, _ = select_ridge(
        responses[:n_train],
        targets[:n_train],
        responses[n_train : n_train + n_val],
        targets[n_train : n_train + n_val],
        np.logspace(-4, 2, 7),
        device="cpu",
    )
    train_scores = score_retrieval(predict_ridge(model, responses[:n_train]), targets[:n_train])
    heldout = predict_ridge(model, responses[n_train + n_val :])
    assert train_scores["cosine_mean"] > 0.95
    assert heldout.shape == targets[n_train + n_val :].shape
    assert np.isfinite(heldout).all()


def test_mlp_learns_a_small_linear_map():
    train_x, train_z, val_x, val_z, test_x, test_z = _linear_problem(
        seed=3, n_train=120, n_val=30, n_test=40, n_voxels=8, n_dim=4, noise=0.01
    )
    model, info = train_mlp(
        train_x,
        train_z,
        val_x,
        val_z,
        hidden_dim=32,
        dropout=0.0,
        weight_decay=0.0,
        max_epochs=40,
        patience=8,
        batch_size=64,
        device="cpu",
        seed=0,
    )
    from neuroclip.models.mlp import predict_mlp

    prediction = predict_mlp(model, test_x, device="cpu")
    scores = score_retrieval(prediction, test_z)
    assert prediction.shape == test_z.shape
    assert info["val_cosine_mean"] > 0.8
    assert scores["cosine_mean"] > 0.8


def test_exp1_runner_on_synthetic_split(tmp_path: Path):
    rng = np.random.default_rng(5)
    n_train, n_val, n_test = 30, 12, 16
    n_voxels, n_dim, repeats = 8, 4, 2
    weight = rng.normal(size=(n_voxels, n_dim)).astype(np.float32) / np.sqrt(n_voxels)

    def signals(n_images: int, start: int):
        ids = np.arange(start, start + n_images, dtype=np.int64)
        responses = rng.normal(size=(n_images, n_voxels)).astype(np.float32)
        return ids, responses, responses @ weight

    train_ids, train_signal, train_targets = signals(n_train, 0)
    val_ids, val_signal, val_targets = signals(n_val, 1000)
    test_ids, test_signal, test_targets = signals(n_test, 2000)
    subject = tmp_path / "processed" / "subj01"
    roi = subject / "rois" / "nsdgeneral"
    roi.mkdir(parents=True)
    train_x = np.repeat(train_signal, repeats, axis=0)
    train_x = train_x + 0.01 * rng.normal(size=train_x.shape).astype(np.float32)
    np.save(roi / "train_X.npy", train_x.astype(np.float32))
    np.save(roi / "train_image_ids.npy", np.repeat(train_ids, repeats))
    np.save(roi / "val_X.npy", val_signal)
    np.save(roi / "val_image_ids.npy", val_ids)
    np.save(roi / "test_X.npy", test_signal)
    np.save(roi / "test_image_ids.npy", test_ids)
    np.savez(
        subject / "split.npz",
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
        gallery_ids=test_ids,
    )
    (subject / "clip").mkdir()
    np.savez(
        subject / "clip" / "embeddings.npz",
        ids=np.concatenate([train_ids, val_ids, test_ids]),
        embeddings=np.concatenate([train_targets, val_targets, test_targets]).astype(np.float32),
    )
    data_config = tmp_path / "data.yaml"
    experiment_config = tmp_path / "exp1.yaml"
    data_config.write_text(
        yaml.safe_dump({"subject": 1, "processed_dir": str(tmp_path / "processed")}),
        encoding="utf-8",
    )
    experiment_config.write_text(
        yaml.safe_dump(
            {
                "experiment": "exp1",
                "data_config": str(data_config),
                "seed": 0,
                "device": "cpu",
                "rois": ["nsdgeneral"],
                "lambdas": {"start": 1.0e-3, "stop": 1.0e3, "num": 5},
                "shuffle_control": {"enabled": True, "seed": 1},
                "statistics": {
                    "bootstrap": True,
                    "permutation": True,
                    "n_boot": 20,
                    "n_perm": 20,
                    "seed": 0,
                },
                "output_dir": str(tmp_path / "outputs" / "exp1"),
            }
        ),
        encoding="utf-8",
    )
    payload = run_experiment(experiment_config)
    assert payload["scores"]["gallery300"]["acc@1"] > 0.8
    assert payload["shuffle_control"]["scores"]["gallery300"]["acc@1"] < 0.5
    assert payload["decision"]["passed"]
    assert (tmp_path / "outputs" / "exp1" / "subj01" / "nsdgeneral" / "metrics.json").is_file()
    assert (tmp_path / "outputs" / "exp1" / "subj01" / "nsdgeneral" / "predictions.npz").is_file()
