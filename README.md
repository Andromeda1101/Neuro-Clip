# Neuro-Clip

从 NSD 功能磁共振反应解码冻结 CLIP 图像表征，并在候选图像库中检索原刺激。实验规则见 [docs/ExperimentPlan.md](docs/ExperimentPlan.md)，研究背景见 [docs/Proposal.md](docs/Proposal.md)。

本阶段包含数据准备、岭回归解码、检索指标，以及四个实验入口。不包含图像重建、扩散模型或跨被试联合训练。

## 环境

```bash
pip install -r requirements.txt
export PYTHONPATH=src
```

需要 Subject 1 的 NSD 预处理 beta、脑区掩膜、`nsd_expdesign.mat` 和刺激 HDF5。文件清单在实验协议的数据附录。数据在 `/home/wzy/data/nsd`，由 `configs/data.yaml` 的 `nsd_root` 指向该目录。

## 运行

```bash
python scripts/prepare_betas.py --config configs/data.yaml
python scripts/extract_clip.py --config configs/data.yaml
python scripts/train_decode.py --config configs/experiments/exp1_decodability.yaml
python scripts/train_decode.py --config configs/experiments/exp2_roi.yaml
python scripts/train_decode.py --config configs/experiments/exp3_scale.yaml
python scripts/train_decode.py --config configs/experiments/exp4_mlp.yaml
python scripts/evaluate.py --predictions outputs/exp1/subj01/nsdgeneral/predictions.npz
```

`prepare_betas.py` 会打印实际图像数、体素数，以及它们相对 8,640 / 300 / 1,000 和 15,724 的差值。这些参考值不是硬性断言。

没有 NSD 原数据时，可以用合成数据检查划分和指标：

```bash
pytest
```
