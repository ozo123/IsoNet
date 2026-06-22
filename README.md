# Isotropic Reconstruction of Electron Tomograms with Deep Learning
# IsoNet version 0.2
[![DOI](https://zenodo.org/badge/222662248.svg)](https://zenodo.org/badge/latestdoi/222662248)

## IsoNet MoE research extensions

This fork adds three mixture-of-experts research frameworks to IsoNet's
TensorFlow 3-D U-Net for cryo-electron tomography missing-wedge correction.
The original preprocessing, iterative refinement, residual output, HDF5 model,
and prediction workflows remain available.

| Mode | Routing direction | Integration |
| --- | --- | --- |
| `moe` | token selects top-k experts | Sparse router at the U-Net bottleneck |
| `hydra` | sample mixes reconstruction heads | K heads with Gaussian mixture likelihood |
| `reverse_moe` | expert selects top-capacity tokens | Expert-choice router at the U-Net bottleneck |

The Hydra mode adapts the mixture mechanism from
[Mixture of Neural Fields for Heterogeneous Reconstruction in Cryo-EM
(NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6860d98b7ba3f331eaf03f5199c2b0be-Abstract-Conference.html).
It transfers the multi-reconstructor and mixture-likelihood ideas to IsoNet's
paired 3-D reconstruction task; it does not reproduce Hydra's full
single-particle image-formation pipeline.

### Quick start

Standard token-choice MoE:

```bash
isonet.py refine subtomo.star \
  --moe_mode moe \
  --moe_num_experts 4 \
  --moe_top_k 2
```

Hydra-style mixture reconstruction:

```bash
isonet.py refine subtomo.star \
  --moe_mode hydra \
  --moe_num_experts 4 \
  --hydra_noise_std 1.0
```

Reverse/expert-choice MoE:

```bash
isonet.py refine subtomo.star \
  --moe_mode reverse_moe \
  --moe_num_experts 4 \
  --reverse_capacity_factor 1.0
```

Use `--moe_mode none` to run the original IsoNet U-Net.

### Code layout

- `models/moe/layers.py`: standard and reverse MoE routing layers.
- `models/moe/hydra.py`: Hydra mixture output, likelihood, metrics, and score table.
- `models/moe/indexed_hydra.py`: paper-faithful stable-sample-ID score-table model.
- `models/unet/model.py`: shared architecture factory.
- `examples/`: one-batch smoke tests for all variants.

See [MOE_INTEGRATION.md](MOE_INTEGRATION.md) for architecture details,
configuration parameters, limitations, and programmatic examples.

### Validation

The framework has been checked on TensorFlow 2.16.2/CPU:

- one forward and training step for all three extensions and the original U-Net;
- dynamic 3-D input sizes;
- HDF5 save/load and continued-training recompilation;
- Hydra posterior-weighted prediction output.

Run the included checks with:

```bash
python examples/smoke_test_moe.py
python examples/smoke_test_indexed_hydra.py
python -m compileall models bin util examples
```

Full cryo-ET training still requires the original IsoNet dependencies, a
compatible TensorFlow/CUDA environment, and prepared subtomogram data.

## Original IsoNet documentation

Update on July8 2022

We maintain an IsoNet Google group for discussions or news.

To subscribe or visit the group via the web interface please visit https://groups.google.com/u/1/g/isonet. 

If you do not have and are not willing to create a Google login, you can also request membership by sending an email to yuntao@g.ucla.edu

After your request is approved, you will be added to the group and will receive a confirmation email. Once subscribed, we request that you edit your membership settings so that your display name is your real name. 

To post to the forum you can either use the web interface or email to isonet@googlegroups.com


## Installation
python version at least 3.5 is required. If you download the package as a zip file from github, please rename the folder IsoNet-master to IsoNet.

1.  IsoNet relies on Tensorflow with version at least 2.0

Please find your cuda version, cuDNN version and corresponding tensorflow version here: https://www.tensorflow.org/install/source#gpu. 

For example, if you are using cuda 10.1, you should install tensorflow 2.3:
```
pip install tensorflow-gpu==2.3.0
```

2.  Install other dependencies

```
pip install -r requirements.txt
```
3.  Add environment variables: 

For example add following lines in your ~/.bashrc
```
export PATH=PATH_TO_ISONET_FOLDER/bin:$PATH 

export PYTHONPATH=PATH_TO_PARENT_FOLDER_OF_ISONET_FOLDER:$PYTHONPATH 
```

or you can run `source source-env.sh` in your terminal, which will export required variables into your environment.

4. Open a new terminal, enter your working directory and run 
```
isonet.py check
```

Tutorial data set and tutorial videos are on google drive https://drive.google.com/drive/folders/1DXjIsz6-EiQm7mBMuMHHwdZErZ_bXAgp

# FAQ:
## 1. IsoNet refine raise OOM error.

This is caused by the insufficient GPU memory.
The solutions are:
1. Specify a smaller batch\_size or use more(powerful) GPUs. The default batch\_size is 4 if you use one GPU, otherwise the default batch\_size is 2 times the number of GPU. Please note the batch_size should be divisible by number of GPUs.
For example, if you have one GPU and get OOM error, please reduce the batch\_size to 1 or 2; If you use 4 GPUs and get OOM error, please reduce the batch\_size to 4.

2. Refine with a smaller cube\_size (not recommended).

## 2.  IsoNet extract ValueError: a must be greater than 0 unless no samples are taken
This could be due to the tomogram thickness is smaller than the size of subtomograms to be extracted. Please make your tomogram thicker in this case.

## 3. Can not see significant improvement after processing with IsoNet
IsoNet is kind of conservative in adding information into missing wedge region. If it can not find reasonable prediction, IsoNet may simply returns the original tomograms back to you. 
However, there are some ways to increase your success rate.
1. IsoNet performs better in high contrast tomograms. That means it will be helpful to tweak the parameters (especially snrfalloff) in CTF deconvolution step to make increase the weight of low resolution information. Or trying with the data acquired with phaseplate first. As far as we know, phaseplate data will always give you good result.

2. Missing wedge caused the nonlocal distributed information. You may observed the long shadows of gold beads in the tomograms, and those long rays can not be fully corrected with sub-tomogram based missing correction in IsoNet, because the receptive field of the network is limited to your subtomogram. This nonlocal information makes it particular difficult to recover the horizontal oriented membrane. There are several ways to improve. **First**, training with subtomograms with larger  cube size, the default cube size is 64, you may want to increase the size to 80, 96, 112 or 128, however this may lead to the OOM error Please refer to FAQ #1 when you have this problem. **Second**, bin your tomograms more. Sometimes we even bin our cellular tomograms to 20A/pix for IsoNet processing, this will of course increase your network receptive field, given the same size of subtomogram. 

3. IsoNet is currently designed to correct missing wedge for tomograms with -60 to 60 degrees tilt range. The other tilt scheme or when the tomograms have large x axis tilt. The results might not be optimal. 
## 4. Can not create a good mask during mask generation step
The mask is only important if the sample is sparsely located in the tomograms. And the mask do not need to be perfect to obtain good result, in other words, including many empty/unwanted subtomograms during the refinement can be tolerated. 

To obtain a good mask, the tomograms should have sufficient contrast, which can be achieved by CTF deconvolution. User defined mask can also be supplied by changing the mask_name field in the star file. Alternately, you can also use subtomograms extracted with other methods and skip the entire mask creation and subtomograms extraction steps.

If you want to exclude carbon area of the tomograms, you can try the new mask boundary feature in version 0.2. It allows you to draw a polygon in 3dmod so that the area outside the polygon will be excluded.
