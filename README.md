# HypDAE-Lite: A Resource-Optimized Take on HypDAE

Few-shot image generation with hierarchical control in hyperbolic space, made to train and run on a consumer GPU.

Based on **HypDAE: Hyperbolic Diffusion Autoencoders for Hierarchical Few-shot Image Generation**
([arXiv:2411.17784](https://arxiv.org/abs/2411.17784), [official code](https://github.com/lingxiao-li/HypDAE)).
Minor Project (MC470502), MCA (AI & IoT), NIT Patna.

## Two versions in this repo

| | [`v1_replication/`](v1_replication) | [`v2_lite/`](v2_lite) |
|---|---|---|
| Goal | Reproduce the paper's inference with the official checkpoints | Retrain a compressed HypDAE that fits a 4-6 GB GPU |
| Backbones | CLIP ViT-L/14 + Stable Diffusion 2.1 | TinyCLIP ViT-8M/16 + TAESD + bk-sdm-tiny UNet |
| Latent size / depth | 1024-d, 30-layer decoder | 512-d (256-d hyperbolic), 18-layer decoder |
| Weights | Official Stage I / Stage II checkpoints (not in repo) | Trained here (8.0M trainable params, not in repo) |
| Hyperbolic ops | `geoopt` (exp/log map, Mobius scaling) | Custom tanh-based projection to the Poincare disk |
| Control | Rescale radius `r_D` (6.2 -> 0.5) | Random perturbation of radius rho (0.15 -> 0.75) |
| Notebooks | `inference_hypdae.ipynb`, `full_inference_hypdae.ipynb`, `reverse.ipynb` | `training.ipynb`, `inference.ipynb` |
| Reported by | Mid-sem report (`docs/mid_sem`) | End-sem report and slides (`docs/end_sem`) |

The v1 state is also tagged as `v1-replication` in git history.

## v2 pipeline

![HypDAE-Lite architecture](v2_lite/results/architecture.png)

Frozen (FP16): TinyCLIP, TAESD, bk-sdm-tiny UNet. Trainable (FP32): semantic MLP, transformer encoder, hyperbolic
linear/decoder, transformer decoder, and a 512->768 conditioning projection. Training minimises the noise-prediction
MSE of the frozen UNet conditioned on the reconstructed code c'.

## Repository layout

```
hypdae-lite/
├── v1_replication/        # paper replication (official checkpoints)
│   ├── notebooks/
│   ├── analysis/          # checkpoint reverse-engineering output
│   └── requirements.txt
├── v2_lite/               # compressed, retrainable version
│   ├── training.ipynb
│   ├── inference.ipynb
│   ├── scripts/           # build_images.py, make_architecture.py
│   ├── results/           # figures used in the report/slides
│   └── requirements.txt
├── docs/
│   ├── mid_sem/           # mid-sem report, slides, title page
│   └── end_sem/           # end-sem report and slides
├── CONTRIBUTING.md
└── README.md
```

## Quick start (v2)

```bash
conda create -n hypdae-lite python=3.10 -y && conda activate hypdae-lite
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install -r v2_lite/requirements.txt
cd v2_lite
```

Expected local (git-ignored) layout inside `v2_lite/`:

```
data/train/<class>/*.jpg      # ImageFolder layout
data/test/<class>/*.jpg
checkpoints/                  # created by training.ipynb
```

1. Run `training.ipynb` to train and write `checkpoints/*_hypdae_trainable_weights.pth`.
2. Run `inference.ipynb` to load checkpoints, generate radius grids and compare init vs final.

For v1 see [`v1_replication/README.md`](v1_replication/README.md).

## Results so far (v2)

Reported in `docs/end_sem/`: about 8.03M trainable parameters, roughly 2 min/epoch on an RTX 3050 Ti laptop GPU
(the reference configuration did not fit), and qualitative grids at four radii. Sample figures are in `v2_lite/results/`.

## Known issues / to reconcile

- **Metric naming:** the report's Section 5.8 calls the init-vs-final comparison "FID", but `inference.ipynb` computes
  a fixed-timestep diffusion loss (init -> final: train 0.1644 -> 0.1596, test 0.2410 -> 0.2303). Either add a real FID
  computation or rename it in the report.
- **Config mismatch:** the report lists micro-batch 1, 30 epochs, and 5.67 GB peak VRAM; `training.ipynb` uses
  micro-batch 64 with 4 accumulation steps, 50 epochs, and logs about 4.6 GB. Keep notebook and report in sync.
- **Hyperbolic maps:** v2 uses a simplified tanh-based projection and an additive perturbation clamped to norm 0.95,
  not the paper's full Mobius operations. Document this as a deliberate approximation.
- **Tiny dataset:** the reported run uses 16 train and 16 test images, so conclusions are qualitative.
- Checkpoints and data are not in the repo; publish the final `.pth` as a GitHub Release.

## Team

Prashant Kumar Mishra (2447021), Shubham Tripathi (2447045), Satyam Bhardwaj (2447052).
Supervisor: Prof. M P Singh, Dept. of CSE, NIT Patna.

## Acknowledgements

Li, Fan, Gong and Yue (HypDAE); Stable Diffusion; OpenAI CLIP; TinyCLIP; TAESD; BK-SDM; `diffusers`; `geoopt`.
