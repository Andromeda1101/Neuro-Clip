# 实验协议：从脑活动解码视觉语义表征

本协议把 [Proposal.md](Proposal.md) 第四节到第七节落成可执行规则。代码实现位于 `src/neuroclip`，配置位于 `configs/`。协议与代码使用同一套名称、种子和指标定义。

本阶段只做一件事：用冻结的 CLIP 图像编码器提供目标表征，用岭回归把视觉皮层反应映射到该空间，再在候选图像库中检索原刺激。图像重建、扩散模型、跨被试联合训练、文本编码器微调，以及低级视觉特征对照（提案方向 B）都不在本阶段执行。

主结论只描述被分析的那一名被试，不外推到全部人类视觉系统。

## 1. 科学问题与操作化假设

问题一：视觉皮层反应能否预测该图像的 CLIP 表征，并在独立图像库中高于随机地找回原图？

问题二：在训练图像、验证图像、测试图像和模型族都相同的条件下，初级视觉区、中间腹侧区、高级腹侧区和全视觉区的检索表现是否不同？体素数量配平之后，差异是否仍然存在？

问题三：检索表现是否随训练图像数量增加，初级区与高级腹侧区的样本需求是否不同？

问题四（可选）：在同一划分上，多层感知机是否比岭回归更好地完成这一映射？

对应假设：

- 假设一：真实配对训练的解码器，在固定检索库上的第一名命中率高于随机检索，也高于打乱配对后重训的解码器。
- 假设二：不预设高级区必然优于初级区。先报告全维度结果，再报告体素数量配平后的结果。只有配平后仍然存在的差异，才解释为脑区表征差异。
- 假设三：训练图像增加时检索表现上升，上升幅度可能因脑区而异，也可能在高比例处接近饱和。

## 2. 数据对象

主实验使用 NSD Subject 1。复现实验在主实验协议冻结后，对 Subject 2 或 Subject 5 整套重跑，只允许该被试自己的验证集重新选择正则化系数。

空间固定为 `func1pt8mm`。反应估计固定为 `betas_fithrf_GLMdenoise_RR`。这是单次刺激的 GLM 估计，不是原始 BOLD 时间序列。教程中约 15,724 个体素的 `nsdgeneral` 掩膜指的是这一体积空间。

每次扫描 session 有 750 个试次。Subject 1 若完成全部 40 个 session，则有 30,000 个试次，对应 10,000 张图像、每张 3 次。实际 session 数以磁盘上的 `betas_session*.nii.gz` 为准，不在代码里写死。

刺激身份使用 73,000 张 NSD 刺激库中的下标。官方 `nsd_expdesign.mat` 里的 `subjectim` 和 `masterordering` 是 1-based，读入后立刻减 1，全流程使用 0-based 下标。

## 3. 预处理

按下面的顺序执行，顺序本身是协议的一部分。

1. 从体积中按脑区掩膜取出体素，形状变为 `(试次, 体素)`。
2. 将 int16 beta 除以 300，得到近似百分比信号变化。读取时使用 NIfTI 原始数值，不重复套用 `scl_slope`。若头信息里的 `scl_slope` 不是 0 或 1，准备脚本必须报警并停止，避免缩放两次。
3. 在每个 session 内部、每个体素上做 z-score（跨该 session 的 750 个试次）。方差接近 0 的体素置为 0。这个 z-score 只用该 session 的边际均值和方差，不用图像身份，因此不把测试图像的标签泄漏进训练。
4. 训练保留每一次重复，作为独立样本。验证和测试对同一图像的重复试次取平均。平均后的行按图像下标升序排列。
5. 体素信度筛选默认关闭。若配置打开，信度只能用训练图像的重复试次计算（分半相关），再把得到的列下标应用到验证和测试。测试图像不能参与筛选。

## 4. 图像表征

编码器固定为 OpenAI CLIP ViT-L/14（`openai/clip-vit-large-patch14`），输出 768 维。只用图像塔，不使用文本塔，不微调。

每张图只编码一次。使用 CLIP 官方预处理。向量做 L2 归一化后写入缓存：

\[
\mathbf z_i = E_{\mathrm{CLIP}}(I_i),\qquad \mathbf z_i \leftarrow \mathbf z_i / \|\mathbf z_i\|_2
\]

训练样本的目标是该试次对应图像的缓存向量。验证和测试的目标与平均后的脑活动行一一对应。岭回归的预测向量不保证单位长度；检索阶段再按余弦相似度计算，分母包含预测向量和候选向量的范数。

## 5. 划分与检索库

划分单位是图像身份，不是试次。同一 `nsdId` 的全部重复试次只能进入一个集合。

规则：

- 测试集：该被试 `subjectim` 前 1,000 个共享图像中，在已下载 session 里出现次数不少于 3 的图像。出现次数不足 3 的共享图像不进入训练、验证或测试，并写入日志。
- 验证集：从该被试实际看过的非共享图像中，用种子 `split_seed` 抽取 `n_val` 张（默认 300）。
- 训练集：其余实际看过的非共享图像。
- 主检索库：从测试图像中用种子 `gallery_seed` 抽取 300 张，记入 `split.npz` 的 `gallery_ids`。四个实验共用这一列表，禁止各实验各自重抽。
- 同时报告全测试集检索。全测试集的 chance 随测试集大小变化，不能和 300 张库的命中率直接比较。

教程中的 8,640 / 300 / 1,000 是核对目标，不是代码里的常数。Subject 1 在 40 个 session 全部可用时，按本规则会得到训练 8,700、验证 300、测试 1,000。两者相差的 60 张训练图像要写进准备日志，不为此去删训练图像。若实际下载的 session 不完整，以日志中的计数为准。

`prepare_betas.py` 在保存前检查三个集合的图像下标两两不相交。检查失败则中止，不写反应矩阵。

实验三抽训练子集时，抽取的是图像，不是试次。被抽中图像的全部训练重复都保留。验证集、测试集和 300 张检索库保持不变。比例为 10%、25%、50%、75%、100%。数量按四舍五入到整数，至少 1 张。100% 只有一个子集。其余每个比例使用 3 个种子（0、1、2）。

## 6. 脑区

四个模型使用四个掩膜。初级区来自 `prf-visualrois`，不使用 `streams` 里名为 early 的区域；后者比 V1–V3 更宽，不能当成初级区。

| 名称 | 体积文件 | 标签值 | 标签名 |
| --- | --- | --- | --- |
| `early_v1v3` | `prf-visualrois.nii.gz` | 1–6 | V1v, V1d, V2v, V2d, V3v, V3d |
| `midventral` | `streams.nii.gz` | 2 | midventral |
| `ventral` | `streams.nii.gz` | 5 | ventral |
| `nsdgeneral` | `nsdgeneral.nii.gz` | 1 | nsdgeneral |

`hV4`（标签 7）不属于初级区。`streams` 的完整标签为：1 early，2 midventral，3 midlateral，4 midparietal，5 ventral，6 lateral，7 parietal。

若存在 FreeSurfer ctab，准备脚本核对这些整数与名称是否一致；不一致则停止。ctab 缺失时使用上表，并在日志中标明未经 ctab 核对。

体素数量配平：取四个脑区体素数的最小值 \(V_{\min}\)。每个脑区在自己的体素列中无放回抽取 \(V_{\min}\) 列，重复 20 次。体素最少的那个脑区每次都保留全部体素，因此这 20 次结果相同。每次都在同一验证集上重新选择 \(\lambda\)。配平比较的是相同输入维度，不是同一批解剖体素。

## 7. 解码器

### 7.1 岭回归（实验一至实验三的唯一模型）

训练前用训练集均值中心化 \(X\) 和 \(Z\)。偏置不参与惩罚，预测时加回：

\[
\hat Z = (X - \bar X) W + \bar Z
\]

\[
\min_W \|(X-\bar X)W - (Z-\bar Z)\|_F^2 + \lambda \|W\|_F^2
\]

当训练试次 \(N \ge V\) 时，对 \(X^\top X\) 做特征分解，在每个 \(\lambda\) 上得到 \(W\)。当 \(N < V\) 时（实验三的小样本、以及较小脑区都可能出现），改用 \(XX^\top\) 的对偶形式。两条路径解的是同一个目标。

\(\lambda\) 网格默认是从 \(10^{0}\) 到 \(10^{8}\) 的 17 个对数间隔点。每个脑区、每个训练子集单独选 \(\lambda\)。选择规则：验证集两两判别准确率最大；若并列，取验证集平均余弦相似度更高者。不用 Acc@1 选参，因为 300 张验证图像上的第一名命中率方差大。

### 7.2 多层感知机（仅实验四）

结构为 `Linear → ReLU → Dropout → Linear`。隐藏层在 1024 与 2048 之间由验证集两两判别准确率选择，并列时比较余弦相似度。Dropout 默认 0.5，权重衰减默认 \(10^{-4}\)，优化器 AdamW，最大学习轮数 100，按验证集平均余弦相似度早停，耐心 10 轮。

MLP 额外使用训练集上的体素均值和标准差做列标准化。岭回归不使用这一步，因为它已经有自己的中心化和 \(\lambda\)。两种模型的训练图像、验证图像和测试图像必须相同。

实验四不加深网络。它回答的是映射是否明显超出线性，不是刷新检索纪录。

## 8. 评价指标

设预测矩阵与候选库矩阵行对齐，第 \(i\) 行是同一张图像。余弦相似度

\[
s(i,j) = \frac{\hat{\mathbf z}_i^\top \mathbf z_j}{\|\hat{\mathbf z}_i\|_2 \|\mathbf z_j\|_2}
\]

- Acc@1：\(s(i,\cdot)\) 的最大值落在 \(j=i\) 的图像比例。随机水平 \(1/N\)。300 张库为 \(1/300 \approx 0.333\%\)。
- Acc@5：真实图像的名次小于 5 的比例。名次按相似度降序，稳定排序。随机水平 \(5/N\)。
- 两两判别：对每个 \(i\) 和每个 \(j\neq i\)，比较 \(s(i,i)\) 与 \(s(i,j)\)。严格更大计 1，相等计 0.5。对所有查询和干扰项取平均。随机水平 50%。验证集选参用的就是这一指标，候选库是全部验证图像。
- 平均余弦：\(s(i,i)\) 的均值。
- MSE：预测向量与真实向量的均方误差，在归一化之前的原始预测上计算。

主报告数字是 300 张检索库，写在 JSON 的 `gallery300` 字段里。全测试集数字写在 `full` 字段。解读时必须标明库大小。若测试集不足 300 张，`gallery300` 改为全部测试图像，chance 改用实际的 \(1/N\)。

## 9. 统计与对照

所有区间和检验都在 300 张主检索库上计算。全测试集只给点估计。

- Bootstrap：对测试图像的逐张命中（或逐张两两判别得分）有放回抽样 1,000 次，种子 0，取 2.5% 与 97.5% 分位作为 95% 区间。候选库固定，不在每次抽样中重建库，因此 chance 保持 \(1/300\)。
- 置换检验：打乱预测行与真实图像的对应关系，重算 Acc@1，重复 1,000 次，种子 0。\(p = (\#\{\mathrm{null}\ge\mathrm{observed}\}+1)/(n_{\mathrm{perm}}+1)\)。
- 打乱配对重训（实验一）：打乱训练集脑活动行与 CLIP 向量的对应关系，验证集和测试集保持真实配对。用同一 \(\lambda\) 网格重训。这是泄漏诊断，不是置换检验的替代。若打乱模型的 Acc@1 区间下界仍然高于 \(1/300\)，先检查图像身份泄漏、检索库对齐和标准化，不把结果解释为解码成功。
- 分半信度：仅用训练图像中至少有 2 次重复的试次。每次重复随机分到两半，各自平均，再按体素计算跨图像的 Pearson \(r\)。报告均值和中位数。信度高而检索差，限制更可能来自映射；信度低而检索差，限制更可能来自测量噪声。信度只用训练集计算。

实验一同时满足下面三条，才称该被试的视觉皮层反应可解码到 CLIP 空间：

1. 300 张库上 Acc@1 的 95% bootstrap 区间下界大于 \(1/300\)。
2. 置换检验 \(p < 0.05\)。
3. 打乱配对重训的模型不满足第 1 条。

## 10. 实验一：可解码性

研究问题：全视觉区反应是否包含足以检索原图的 CLIP 空间信息？

固定项：Subject 1，`nsdgeneral`，岭回归，第 5 节的划分和检索库，第 3 节的预处理。

变量：无。本实验不比较脑区。

对照：

1. 真实配对训练。
2. 训练集配对打乱后重训。
3. 随机检索的解析 chance，而不是再训一个随机模型。

指标：Acc@1、Acc@5、两两判别、平均余弦、MSE，外加第 9 节的区间、置换检验和训练分半信度。

结果文件：`outputs/exp1/subj01/nsdgeneral/`。

预期图表：若干测试图像的原图、检索第一名和名次；300 张库上的命中率及 chance 参照线。

失败时如何解释：

- 三条判定有任何一条不满足：报告为在该协议下未能证明可解码，并优先核对泄漏和数据版本。
- 命中率不高，但检索近邻在物体或场景上明显相关：这不是 Acc@1 成功，可以在案例图里单独描述为部分语义邻近，不能写成身份恢复。

## 11. 实验二：脑区比较

研究问题：四个视觉范围的语义检索表现是否不同；差异是否只是体素数量不同造成的？

固定项：与实验一相同的图像划分、检索库、预处理和岭回归族。

变量：脑区 `early_v1v3`、`midventral`、`ventral`、`nsdgeneral`。每个脑区独立选 \(\lambda\)。

两个分析都要做：

1. 全维度：各脑区使用自己的全部体素。
2. 配平：20 次抽到 \(V_{\min}\)，每次重选 \(\lambda\)。报告 20 次的均值，以及这 20 个点的 2.5% 与 97.5% 分位。

指标与实验一的点估计相同。Bootstrap 和置换检验至少对全维度的四个模型、在 300 张库的 Acc@1 上各做一次。

预期图表：四脑区的 Acc@1、Acc@5、两两判别，全维度和配平各一组，不能画在同一根没有说明的柱子里。

失败时如何解释：

- 全维度有差异、配平后差异消失：解释为输入维度差异，不解释为层级差异。
- 配平后区间仍然分开：可以在该被试上描述为脑区表征差异。不预设方向。
- 初级区不低于高级区：这是可报告的结果，不另换掩膜直到方向符合假设二。

## 12. 实验三：训练图像数量

研究问题：检索表现如何随训练图像数量变化；初级区、高级腹侧区和全视觉区是否表现出不同的上升或饱和？

固定项：验证集、测试集、300 张检索库、预处理、岭回归。

变量：

- 脑区：`early_v1v3`、`ventral`、`nsdgeneral`。中间腹侧区不进入本实验，以控制计算量。
- 训练图像比例：10%、25%、50%、75%、100%。
- 子集种子：比例小于 100% 时为 0、1、2。100% 只跑种子 0，因为子集就是全集。

每次都在该子集对应的验证预测上重选 \(\lambda\)。验证集图像集合不变。

指标：300 张库的 Acc@1、Acc@5、两两判别。每个比例报告 3 个种子的均值（100% 为单次值）。

预期图表：横轴为训练图像数，纵轴为 Acc@1，三条曲线对应三个脑区，种子以点标出。

如何描述曲线：若 75% 与 100% 的 Acc@1 均值之差小于 100% 均值的 5%，记为在该脑区、该范围内接近饱和。若更大比例的均值持续高于更小比例，记为仍在上升。两种描述可以分别发生在不同脑区。

## 13. 实验四：线性与非线性

仅在实验一的三条判定已经满足、实验二的全维度结果已经保存之后运行。

研究问题：同一映射上，带验证集早停的 MLP 是否高于岭回归？

固定项：划分、检索库、预处理、评价指标。

变量：

- 模型：岭回归，以及隐藏层为 1024 或 2048 的 MLP（由验证集选择其中一个）。
- 脑区：`nsdgeneral`、`early_v1v3`、`ventral`。

每个脑区先得到岭回归结果，再得到 MLP 结果。报告两者的 300 张库指标，以及 MLP 减去岭回归的 Acc@1 差值。不对差值做跨被试推断。

预期图表：三个脑区上两种模型的 Acc@1 并排。

如何解释：

- MLP 明显高于岭回归：在该协议下，线性映射没有用尽脑活动与 CLIP 表征之间的关系。
- 两者接近：当前数据规模下，岭回归已经足够描述这一映射。
- 不为了扩大差值而增加层数或更换目标编码器。

## 14. 复现被试

Subject 2 或 Subject 5 使用同一配置，只改 `subject`。划分仍按第 5 节从该被试的 `subjectim` 和实际 session 生成，不套用 Subject 1 的图像列表。\(\lambda\) 和 MLP 隐藏层都在该被试的验证集上重选。检索库种子仍是 0，但抽到的图像随该被试的测试集变化，解读时分开写。

复现的作用是看方向是否一致，不是把两名被试的试次拼在一起训练。

## 15. 代码入口与结果文件

配置：

- `configs/data.yaml`：数据根目录、被试、划分种子、检索库、脑区列表、CLIP 名称。
- `configs/experiments/exp1_decodability.yaml`
- `configs/experiments/exp2_roi.yaml`
- `configs/experiments/exp3_scale.yaml`
- `configs/experiments/exp4_mlp.yaml`

命令（在仓库根目录执行）：

```bash
python scripts/prepare_betas.py --config configs/data.yaml
python scripts/extract_clip.py --config configs/data.yaml
python scripts/train_decode.py --config configs/experiments/exp1_decodability.yaml
python scripts/train_decode.py --config configs/experiments/exp2_roi.yaml
python scripts/train_decode.py --config configs/experiments/exp3_scale.yaml
python scripts/train_decode.py --config configs/experiments/exp4_mlp.yaml
python scripts/evaluate.py --predictions outputs/exp1/subj01/nsdgeneral/predictions.npz
```

准备阶段写出：

```text
data/processed/subj01/meta.json
data/processed/subj01/split.npz
data/processed/subj01/clip/embeddings.npz
data/processed/subj01/rois/<roi>/{train,val,test}_*.npy
```

`meta.json` 至少包含：session 数、试次数、三个集合的图像数、各脑区体素数、与 8,640 / 300 / 1,000 和 15,724 的差值、ctab 核对状态。

每个实验写出 `metrics.json`。预测向量写入 `predictions.npz`，供 `evaluate.py` 重算指标。图表从这些 JSON 取值，不另记一份手抄数字。

## 16. 数据附录

数据根目录是 `/home/wzy/data/nsd`，与 `configs/data.yaml` 的 `nsd_root` 一致。只需要一名被试的下列文件。

```text
/home/wzy/data/nsd/nsddata_betas/ppdata/subj01/func1pt8mm/betas_fithrf_GLMdenoise_RR/betas_sessionXX.nii.gz
/home/wzy/data/nsd/nsddata/ppdata/subj01/func1pt8mm/roi/nsdgeneral.nii.gz
/home/wzy/data/nsd/nsddata/ppdata/subj01/func1pt8mm/roi/prf-visualrois.nii.gz
/home/wzy/data/nsd/nsddata/ppdata/subj01/func1pt8mm/roi/streams.nii.gz
/home/wzy/data/nsd/nsddata/experiments/nsd/nsd_expdesign.mat
/home/wzy/data/nsd/nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5
/home/wzy/data/nsd/nsddata/freesurfer/subj01/label/prf-visualrois.mgz.ctab   # 可选，用于核对
/home/wzy/data/nsd/nsddata/freesurfer/subj01/label/streams.mgz.ctab           # 可选，用于核对
```

`nsd_stimuli.hdf5` 中的图像数组名为 `imgBrick`，形状 `(73000, 425, 425, 3)`。

核对目标（不是断言）：

- 训练 / 验证 / 测试图像数：8,640 / 300 / 1,000。本协议在完整 Subject 1 上的期望是 8,700 / 300 / 1,000。
- `nsdgeneral` 体素数：约 15,724。
- 共享测试图像每张 3 次重复。
- CLIP 缓存维度：768。

数据未下载时，单元测试用合成矩阵验证无泄漏划分、chance 水平和岭回归对已知线性映射的恢复，不读取上述文件。
