# HypDAE-Lite: A Resource-Optimized Take on HypDAE

Few-shot image generation with hierarchical (hyperbolic) control, aimed at running on modest hardware.

This project is built on **HypDAE: Hyperbolic Diffusion Autoencoders for Hierarchical Few-shot Image Generation**
([arXiv:2411.17784](https://arxiv.org/abs/2411.17784), [official code](https://github.com/lingxiao-li/HypDAE)).
It is a Minor Project I (MC470502) at NIT Patna, MCA (AI & IoT), 5th semester.

## Idea in one paragraph

HypDAE encodes an image's semantic code (from CLIP) into the Poincaré ball. The distance from the origin acts as an
*abstraction level*: points near the boundary hold fine-grained identity, points near the centre hold abstract
concepts. Rescaling the radius and decoding with Stable Diffusion 2.1 gives hierarchical variations of one reference
image. The official training needs 2 x A800 GPUs (Stage I) and an RTX 4090 (Stage II). **HypDAE-Lite** explores a
lighter inference path.

## Status

| Part | State |
|---|---|
| Conceptual demo (CLIP -> exp map -> radius rescale -> log map -> SD 2.1) | Done |
| Full pipeline with Stage II adapter and pretrained checkpoints | Done (CPU-oriented, needs cleanup) |
| Checkpoint reverse-engineering (layer shapes, parameter counts) | Done |
| Mid-semester report and slides | Done |
| Resource optimization (fp16 / GPU, speed, memory) | **Next** |
| Quantitative evaluation (FID, LPIPS) | **Not started** |

## Repository layout

```
hypdae-lite/
├── notebooks/
│   ├── inference_hypdae.ipynb        # minimal demo, no trained Stage II weights
│   ├── full_inference_hypdae.ipynb   # Stage II adapter + checkpoint loading + hierarchical generation
│   └── reverse.ipynb                 # checkpoint analysis (Stage I .ckpt, Stage II .pt)
├── analysis/
│   └── checkpoint_analysis_complete.json   # output of reverse.ipynb
├── docs/                             # mid-sem report, slides, title page
├── requirements.txt
├── CONTRIBUTING.md
└── README.md
```

## Setup

```bash
conda create -n hypdae-lite python=3.10 -y
conda activate hypdae-lite
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # pick your CUDA version
pip install -r requirements.txt
```

### Files not stored in this repo

Large files are git-ignored. Put them next to the notebooks:

```
notebooks/
├── data/animals/animals/<class>/*.jpg                      # Animal Faces dataset
└── checkpoints/
    ├── stage-1-animalfaces-epoch=3D000037.ckpt             # official Stage I checkpoint
    └── stage-2-animalfaces-iteration_52500.pt              # official Stage II checkpoint
```

Get the checkpoints and dataset links from the [official HypDAE repo](https://github.com/lingxiao-li/HypDAE).
The base model `Manojb/stable-diffusion-2-1-base` and CLIP `openai/clip-vit-large-patch14` download automatically
from Hugging Face.

## Usage

```bash
cd notebooks
jupyter notebook
```

Open `inference_hypdae.ipynb` first (no checkpoints needed), then `full_inference_hypdae.ipynb`.
Radius targets such as `[6.2, 4.0, 2.0, 0.5]` go from fine-grained identity to abstract.

## Known issues (good first tasks)

- `full_inference_hypdae.ipynb` forces `DEVICE="cpu"` but also uses `torch.autocast("cuda")` and `.half()`; make device handling consistent.
- Stage I is not applied at inference: SD 2.1 base is loaded from Hugging Face and the Stage I MLP / fine-tuned UNet and DDIM-inverted `z_T` are not used.
- Stage II weights are loaded with `strict=False`; verify no keys are silently skipped.
- No FID / LPIPS numbers yet; all reported numbers in the docs come from the paper.

## Team

| Name | Roll No. |
|---|---|
| Prashant Kumar Mishra | 2447021 |
| Shubham Tripathi | 2447045 |
| Satyam Bhardwaj | 2447052 |

Supervisor: Prof. M P Singh, Department of CSE, NIT Patna.

## Acknowledgements

Based on the work of Li, Fan, Gong and Yue (HypDAE). Uses Stable Diffusion 2.1, OpenAI CLIP, `diffusers`, and `geoopt`.
