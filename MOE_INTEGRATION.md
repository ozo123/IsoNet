# MoE architectures for IsoNet

This branch adds three experimental routing architectures to the original
TensorFlow 3-D U-Net while preserving the existing IsoNet data preparation,
iterative refinement, residual reconstruction, model saving, and prediction
entry points.

## Implemented variants

### 1. Standard token-choice MoE

`moe_mode=moe` inserts a sparse router at the U-Net bottleneck. Every spatial
bottleneck token computes probabilities over all experts, selects its top-k
experts, and combines their channel-MLP outputs. A Switch-style auxiliary loss
discourages expert collapse.

This is the lowest-risk first experiment because its input/output contract is
identical to the original U-Net.

### 2. Hydra-style mixture reconstruction

`moe_mode=hydra` adapts the transferable parts of Hydra
([Levy et al., NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6860d98b7ba3f331eaf03f5199c2b0be-Abstract-Conference.html)):

- a shared IsoNet feature extractor;
- K independent reconstruction heads;
- one class-probability vector per subtomogram;
- a Gaussian mixture reconstruction loss evaluated with `logsumexp`.

The normal IsoNet CLI uses an amortized feature gate because the original data
generator returns only `(input_volume, target_volume)` and has no stable sample
ID. The paper-faithful score-table option is separately exposed as
`IndexedHydraUnet`; it expects `[volume, sample_id]` and learns a class score
vector for every training sample, matching the mechanism in the
[official Hydra code](https://github.com/ml-struct-bio/hydra).

Hydra outputs are internally packed as K expert channels plus K broadcast
probability channels so legacy `model.fit(x, y)` and HDF5 model files continue
to work. The prediction path automatically returns the posterior-weighted
single reconstruction.

IsoNet loads HDF5 models with `compile=False` and recompiles them before
training. This avoids Keras 3's inability to deserialize some legacy string
metrics while preserving compatibility with older TensorFlow releases.

Important distinction: Hydra was designed for heterogeneous single-particle
cryo-EM reconstruction with neural fields, pose inference, CTF handling, and
2-D projection likelihoods. This integration transfers its mixture model to
IsoNet's paired 3-D missing-wedge correction objective; it is not a replacement
for Hydra's full image-formation model.

### 3. Reverse/expert-choice MoE

`moe_mode=reverse_moe` reverses the assignment direction. Each expert scores all
bottleneck tokens and selects its own top-capacity set. When several experts
select a token, their outputs are normalized across experts. Unselected tokens
stay on the residual path. A coverage penalty exposes routing collapse during
training.

## CLI usage

Run from the parent directory of the cloned `IsoNet` package after activating a
TensorFlow environment compatible with the original repository.

Original U-Net:

```bash
isonet.py refine subtomo.star --moe_mode none
```

Standard MoE:

```bash
isonet.py refine subtomo.star \
  --moe_mode moe \
  --moe_num_experts 4 \
  --moe_top_k 2 \
  --moe_hidden_multiplier 2.0 \
  --moe_aux_loss_weight 0.01
```

Hydra-style mixture:

```bash
isonet.py refine subtomo.star \
  --moe_mode hydra \
  --moe_num_experts 4 \
  --hydra_noise_std 1.0 \
  --hydra_gate_temperature 1.0
```

Reverse MoE:

```bash
isonet.py refine subtomo.star \
  --moe_mode reverse_moe \
  --moe_num_experts 4 \
  --reverse_capacity_factor 1.0 \
  --reverse_min_capacity 4 \
  --moe_aux_loss_weight 0.01
```

All options are stored in IsoNet's per-iteration JSON files, so continuation
runs retain the selected architecture.

## Programmatic construction

```python
from IsoNet.models.unet.model import Unet

model = Unet(
    filter_base=32,
    depth=3,
    convs_per_depth=3,
    moe_mode="moe",  # "none", "hydra", or "reverse_moe"
    moe_num_experts=4,
    moe_top_k=2,
)
```

Hydra score-table experiment:

```python
from IsoNet.models.moe import IndexedHydraUnet

model = IndexedHydraUnet(
    num_samples=10000,
    num_experts=4,
)

# Dataset contract:
# model.fit([volume_batch, stable_sample_id_batch], target_batch)
```

For unseen validation or prediction volumes, the indexed version needs a
defined policy for class scores. Use the feature-gated CLI variant for normal
IsoNet inference, or optimize/freeze new score rows explicitly.

## Validation

The smoke test builds all four model modes, trains one small batch, and checks
that prediction returns one 3-D volume:

```bash
python examples/smoke_test_moe.py
python examples/smoke_test_indexed_hydra.py
```

These commands require TensorFlow. Source-only checks can be run without it:

```bash
python -m compileall models bin util examples
```

## Main extension points

- `models/moe/layers.py`: standard and reverse routing algorithms.
- `models/moe/hydra.py`: score table, mixture packing, likelihood, and inference.
- `models/moe/indexed_hydra.py`: stable-sample-ID Hydra experiment.
- `models/unet/builder_fullconv.py`: bottleneck adapter hook.
- `models/unet/model.py`: architecture factory.
- `models/unet/predict.py`: Hydra posterior-weighted output conversion.

The current expert implementation evaluates all expert MLPs and sparsifies
routing/gradients. This is intentional for TensorFlow-version portability.
Grouped sparse dispatch can later replace the dense evaluation without changing
the public model configuration.
