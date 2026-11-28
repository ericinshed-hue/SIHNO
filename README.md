# SIHNO

Source code, data, and pretrained weights for the paper **Symmetry-Imbued Hamiltonian Neural Operator Architecture for Stress Field Prediction of Porous Metamaterials**.

SIHNO predicts the von Mises stress field of a porous metamaterial slice. A rotation-steerable lattice projector (RSLP) encodes in-plane geometric symmetry, and a Hamiltonian-fueled propagator (HFP) couples that representation with an energy-structured latent state. A slice-aware convolutional decoder then reconstructs the stress image.

Xinyu Lu, Kang Wang, Guodong Yi, Shuyou Zhang, and Jianrong Tan.  
State Key Laboratory of Fluid Power and Mechatronic Systems, Zhejiang University.

## Layout

```
data/stress_slices/          100 grayscale slices (image/) and stress labels (gt/)
models/                      RSLP, HFP, decoder attention, and baseline networks
evaluation/                  dataset split and metrics
Metamaterial/Train_04_SlotPiHam.py
Metamaterial/Train_ablation.py
Metamaterial/result_04_SlotPiHam.ipynb
Metamaterial/Models/         released SIHNO checkpoint and training curves
Metamaterial/Models/Comp/    baseline checkpoints used in the paper
Metamaterial/Models/Ablation/  full model, without RSLP, without HFP
```

## Environment

A CUDA GPU is recommended. The released SIHNO checkpoint was trained on one NVIDIA GeForce RTX 4080. Install a PyTorch build that matches your CUDA version, then install the remaining packages:

```bash
pip install -r requirements.txt
```

## Data

`data/stress_slices/image` holds the topology slices and `data/stress_slices/gt` holds the corresponding von Mises stress fields. There are 100 pairs of 64×64 grayscale images. The filename `slice_Z_<z>.png` stores the build-height coordinate used as the layer input.

The training script and the notebook use the same split: 60% train / 40% validation, shuffled with seed 42.

The stress-slice dataset is released with this repository so the paper experiments can be rerun. The MIT license covers the code.

## Train SIHNO

From the repository root:

```bash
python Metamaterial/Train_04_SlotPiHam.py
```

The script reads `data/stress_slices` and writes the best checkpoint to `Metamaterial/Models/MM_04_SlotPiHam.tar`, together with the loss history and a training summary. These are the settings that produced the released checkpoint:

| Setting | Value |
| --- | --- |
| Optimizer | AdamW |
| Learning rate | 1e-3 |
| Weight decay | 1e-3 |
| Scheduler | OneCycleLR |
| Loss | L1 |
| Batch size | 16 |
| Epochs | 200 |
| Train / validation | 60% / 40%, seed 42 |
| Augmentation | random D4 rotation and flip |
| Hamiltonian gradients | detached for the first 50 epochs |
| Parameters | 1,253,137 |
| Best validation L1 | 0.0540 |

Training the released run took about 317 seconds on the RTX 4080.

## Ablation

`Train_ablation.py` trains the three variants reported in the paper. Checkpoints are already in `Metamaterial/Models/Ablation/`.

```bash
python Metamaterial/Train_ablation.py --name full_v2
python Metamaterial/Train_ablation.py --no-d4-proj --name no_d4proj
python Metamaterial/Train_ablation.py --no-hamiltonian --name no_ham
```

`no_d4proj` removes the rotation-steerable projector (RSLP). `no_ham` removes the Hamiltonian propagator (HFP).

## Reproduce the figures

Open `Metamaterial/result_04_SlotPiHam.ipynb` and run it with the working directory set to `Metamaterial/`. The notebook loads the released SIHNO weights, the baseline checkpoints, and the ablation checkpoints, then evaluates standard accuracy, rotation robustness, physics metrics, and the ablation study.

Cached curves are included so the continuous-rotation, ablation, and sample-efficiency plots do not have to be recomputed:

- `cache_rot_continuous_curves.pkl`
- `paper_ablation_results.pkl`
- `paper_ablation_rot_curve_data.npz`
- `paper_sample_efficiency.pkl`

If a checkpoint is missing, the notebook trains that baseline for 200 epochs and saves it under `Metamaterial/Models/Comp/`.

## Citation

```bibtex
@article{lu2026sihno,
  title   = {Symmetry-Imbued Hamiltonian Neural Operator Architecture for Stress Field Prediction of Porous Metamaterials},
  author  = {Lu, Xinyu and Wang, Kang and Yi, Guodong and Zhang, Shuyou and Tan, Jianrong},
  year    = {2026}
}
```
