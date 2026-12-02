# VTDA

**Visual and Temporal Dual Adaptation for 3D Few-Shot Class-Incremental Learning**

VTDA combines point-cloud and depth-map features through an instance-dependent gate (ViA). A memory utility function (TeA) weights historical memory values according to their predicted classification benefit. Incremental learning updates the memory and unprotected alignment weights. Test-time classification uses all seen classes without an object-level task ID or raw old-exemplar replay.

## Main experiments

| Protocol | Sequence after the ShapeNet55 base | Classes per session | 
| --- | --- | --- |
| S2S | ModelNet40 | 55, 4, 4, 4, 4, 4, 4 | 
| S2R-Indoor | ScanObjectNN | 55, 4 | 
| S2R-Outdoor | Sydney Urban Objects | 55, 4, 4, 1 | 
| Ext-S | ModelNet40 → Sydney Urban Objects | 55, 4, 4, 4, 3, 4, 3 |
| Ext-R | ScanObjectNN → Sydney Urban Objects | 55, 4, 4, 4, 1 | 

The manifests in `configs/` contain the actual seed-42 class order, training supports and test object IDs. Each incremental class has five training examples. Subsequent datasets in the real-scan and extended protocols use cumulative semantic filtering. The published names S2R-In and S2R-Out correspond to the CLI names S2R-Indoor and S2R-Outdoor.

## Setup

The environment records the original Linux CUDA stack. Training and point-cloud inference require a CUDA GPU.

```bash
conda env create -f environment.yml
conda activate vtda
mkdir -p third_party weights
git clone https://github.com/HIT-leaderone/FILP-3D.git third_party/FILP-3D
git -C third_party/FILP-3D checkout bff67e85d11f3505c326e40bf4056891038c6db0
```

Obtain the [depth encoder](https://drive.google.com/file/d/1ZAnIANNMqRRRmaVtk8Kp93s_NkGU51zv/view) and [DGCNN checkpoint](https://drive.google.com/file/d/1EG7zh8J_IE4rN9aNb_z7ePkAIwD9SwfB/view) from the FILP-3D resource instructions. The fixed projection is supplied by the FILP-3D checkout. Their paths are

```text
third_party/FILP-3D/pre_builts/vit32/best_eval.pth
third_party/FILP-3D/pre_builts/point/dgcnn_occo_cls.pth
third_party/FILP-3D/feats_p/feats_p.pth
```

OpenAI CLIP supplies the ViT-B/32 architecture and text encoder. It loads its pretrained weights on first use. The front end verifies the three FILP-3D resource hashes before use. Custom locations for the depth and point checkpoint files can be supplied with `--depth-weights` and `--point-weights`.

## Data

Obtain ShapeNet55 point files and aligned ModelNet40 meshes from the [FILP-3D data instructions](https://github.com/HIT-leaderone/FILP-3D#data-preparation). Real-scan protocols use the [ScanObjectNN main split](https://hkust-vgd.github.io/scanobjectnn/) and [Sydney Urban Objects](https://www.acfr.usyd.edu.au/papers/SydneyUrbanObjectsDataset.shtml). Prepare the real-scan files with

```bash
python tools/prepare_real.py --scan-main-split /path/to/main_split \
  --sydney-root /path/to/sydney-urban-objects-dataset --data-root data
```

Either source argument can be supplied independently. Arrange the datasets as follows

```text
data/
  ShapeNet55/shapenet_pc/*.npy
  ModelNet40_manually_aligned/<class>/{train,test}/*.off
  ScanObjectNN/{training,test}/*.npy
  SydneyUrbanObjects/{train,test}/*.npy
```

Check resource hashes, dependencies, CUDA and every referenced object before training

```bash
python -m vtda.check_setup --filp-root third_party/FILP-3D --data-root data \
  --protocols S2S S2R-Indoor S2R-Outdoor Ext-S Ext-R
```

## Training

The full training implementation has two entry points. All commands below run from the repository root and expect new output paths.

First learn the memory utility function and key/value mappings using pseudo-tasks formed exclusively from the base training set

```bash
python -u -m vtda.utility --filp-root third_party/FILP-3D --data-root data \
  --output outputs/utility.pt
```

Then train the formal base ViA, fit a fresh persistent memory, and train the selected incremental sequence

```bash
python -u -m vtda.train --protocol S2S --reader outputs/utility.pt \
  --filp-root third_party/FILP-3D --data-root data --output outputs/S2S
```

A supplied `utility.pt` can replace the first command's output. To continue directly from the supplied common base, use `--base weights/base.pt` in place of `--reader outputs/utility.pt`. The base bundle contains the fitted ViA, persistent memory, frozen reader, base prototypes and text embeddings.

Train and evaluate all five protocols sequentially from the common base with

```bash
python -u run_experiments.py --mode train --base weights/base.pt \
  --filp-root third_party/FILP-3D --data-root data --output outputs/main
```

To retrain the formal base and incremental sequence for each protocol, replace `--base weights/base.pt` with `--reader outputs/utility.pt`. The runner records `status.json`, a training log and an evaluation log per protocol, session checkpoints, per-class counts and a `summary.csv`. It stops on a failed command and preserves completed results. Individual checkpoints can be evaluated independently.

The formal base uses 10 epochs of depth alignment, followed by 10 epochs of point alignment and gate training with depth alignment fixed. The initial 3D gate contribution is 0.1, with gate updates starting after five warm-up epochs. The auxiliary reader uses 60 epochs with classification and candidate-benefit KL supervision. Formal base memory fitting uses 10 epochs. Incremental training uses 20 epochs, eight point augmentations, 64 memory vectors, residual scale 0.2 and stability weight 0.5. The active alignment ratio is 0.5. At least 10% of active connections are selected from unprotected positions whenever available. Historical weights are restored after optimizer updates. The gate, normalization state, view aggregation coefficients and learned reading rule remain fixed after base fitting.

## Evaluation and metrics

Place the separately supplied adaptation bundles in `weights/`

```text
weights/
  utility.pt
  base.pt
  S2S.pt
  S2R-Indoor.pt
  S2R-Outdoor.pt
  Ext-S.pt
  Ext-R.pt
```

Verify their checksums and evaluate all five task settings

```bash
cd weights
sha256sum -c ../configs/weights.sha256
cd ..
python -u run_experiments.py --mode evaluate --weights weights \
  --filp-root third_party/FILP-3D --data-root data --output outputs/evaluation
```

Use `--protocols S2S` to run one setting. To evaluate a checkpoint produced by training

```bash
python -m vtda.evaluate --weights outputs/S2S/session_06.pt \
  --filp-root third_party/FILP-3D --data-root data --output outputs/S2S-evaluation
```

Evaluation saves `counts.csv` and `metrics.json`. The CSV stores each class's correct and total counts at each session. JSON files and `summary.csv` report accuracies in percent and forgetting in percentage points. Console JSON records use fractions. `Acc` measures accuracy over all seen test examples, `mAcc` averages it across sessions, and final `BAcc` averages per-class recall. `A_base` and `A_inc` measure final accuracy on base and incremental examples, respectively, with predictions over all seen classes. `F` averages each historical group's best preceding accuracy minus its final accuracy. A negative value indicates improvement for that group.

Recompute the archived S2S results directly from counts without rendering or checkpoint downloads

```bash
python -m vtda.metrics --protocol S2S --counts results/s2s_counts.csv
```

| Final Acc | mAcc | BAcc | F | A_base | A_inc |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 81.5 | 84.6 | 67.4 | 8.8 | 85.9 | 46.9 |

The inference rules are explicit in `vtda/inference.py`. For S2S and S2R-Indoor, prototype similarity receives weight 0.75 and current-session text similarity receives weight 0.25. For S2R-Outdoor and Ext-R, both similarities are computed using each class's introduction state with the same mixture. Ext-S selects a session state using the top-two visual-prototype similarity margin and classifies over all seen classes. These decisions use model features and stored training prototypes. Each checkpoint contains the memory and masks needed for the selected rule.

## Code map

| Source | Purpose |
| --- | --- |
| `vtda/frontend.py` | Frozen depth encoder, DGCNN and six-view rendering |
| `vtda/visual.py` | ViA alignment and instance-dependent gate |
| `vtda/sparse.py`, `vtda/protection.py` | Connection selection and historical weight protection |
| `vtda/memory.py` | TeA reading, null option and benefit supervision |
| `vtda/utility.py` | Base-class pseudo-task learning |
| `vtda/train.py`, `vtda/training.py` | Formal base and incremental training |
| `vtda/inference.py` | Text/prototype scoring and session selection |
| `vtda/evaluate.py`, `vtda/metrics.py` | Prediction counts and continual metrics |
| `run_experiments.py` | Sequential main experiment runner |

## Validation and attribution

Run `python -m unittest discover -s tests -v` for CPU checks of protection, capacity, utility supervision, object partitions and metric definitions. All seven checks passed. The packaged S2S counts reproduce the table above. On an RTX 3090, two point clouds were used to compare scores with the preceding public inference implementation at all 25 archived session states across the five protocols. Scores matched exactly. Short GPU checks also exercised one incremental epoch, both visual base stages, fresh base-memory fitting, and the benefit-supervised reader backward pass. Full multi-protocol retraining has not been repeated during this packaging pass. Mesh sampling and numerical kernels can affect regenerated predictions.

The VTDA code retains the existing MIT license. Obtain the pretrained models, rendering code and datasets from their original providers under their terms. See [THIRD_PARTY.md](THIRD_PARTY.md) for FILP-3D, CLIP2Point, OpenAI CLIP, PyTorch3D and Winning Subnetworks attribution.
