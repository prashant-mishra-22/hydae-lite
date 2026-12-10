# build_images.py — run from project root
import os, shutil, glob, sys

ROOT = os.path.abspath(os.getcwd())
IMG  = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
print(f"Output dir: {IMG}\n")

copied, missing = [], []

def _copy(src, dst_name):
    if not os.path.exists(src):
        missing.append(src)
        print(f"  [MISSING] {src}")
        return
    dst = os.path.join(IMG, dst_name)
    shutil.copy2(src, dst)
    copied.append(dst_name)
    print(f"  [OK] {src}  ->  {dst_name}")

# ---------- 1. Training-curve PNGs from logs/ ----------
LOG_RENAMES = {
    "curve_hist_loss.png":        "curve_hist_loss.png",
    "curve_cummin.png":           "curve_cummin.png",
    "curve_epoch_bands.png":      "curve_epoch_bands.png",
    "curve_rolling_avg.png":      "curve_rolling_avg.png",
    "curve_boxplot.png":          "curve_boxplot.png",
    "curve_improvement.png":      "curve_improvement.png",
    "curve_fid.png":              "curve_fid.png",
}
# The three original curves from the training notebook — try all plausible names.
ORIGINAL_CURVES = [
    # (source-name pattern,        output-name)
    ("best_step*.png",             "curve_best_step.png"),
    ("epoch_avg*.png",             "curve_epoch_avg.png"),
    ("per_step*.png",              "curve_per_step.png"),
    ("*best*epoch*.png",           "curve_best_step.png"),
    ("*epoch*avg*.png",            "curve_epoch_avg.png"),
    ("*per*step*.png",             "curve_per_step.png"),
]

print("--- logs/ curves ---")
for src_name, dst_name in LOG_RENAMES.items():
    _copy(os.path.join(ROOT, "logs", src_name), dst_name)

for pattern, dst_name in ORIGINAL_CURVES:
    hits = glob.glob(os.path.join(ROOT, "logs", pattern))
    if hits and dst_name not in copied:
        _copy(sorted(hits)[0], dst_name)

# ---------- 2. Eval bar chart from outputs/curves/ ----------
print("\n--- outputs/curves/ ---")
_copy(os.path.join(ROOT, "outputs", "curves", "init_vs_final.png"),
      "outputs_curves_init_vs_final.png")

# ---------- 3. Class grids (2 train + 2 test from the final checkpoint) ----------
print("\n--- final checkpoint grids ---")
for split in ("train", "test"):
    split_dir = os.path.join(ROOT, "outputs", "final", split)
    if not os.path.isdir(split_dir):
        missing.append(split_dir); print(f"  [MISSING DIR] {split_dir}"); continue
    grids = sorted(glob.glob(os.path.join(split_dir, "*.png")))
    for idx, src in enumerate(grids[:2], start=1):
        base = os.path.splitext(os.path.basename(src))[0]
        # Normalise the output name to what LaTeX expects.
        dst = f"outputs_final_{split}_class{idx}.png"
        _copy(src, dst)
        print(f"    (source class name: {base})")

# ---------- 4. Figures from the paper (adjust paths if yours differ) ----------
# Optional — edit these paths to where you actually saved the two paper figures.
print("\n--- paper figures (optional) ---")
PAPER_FIGS = [
    ("paper_figures/poincare_disk.png",     "poincare_disk.png"),
    ("paper_figures/architecture.png",      "architecture_hypdae_lite.png"),
]
for src_rel, dst_name in PAPER_FIGS:
    _copy(os.path.join(ROOT, src_rel), dst_name)

# ---------- 5. Manifest ----------
print("\n" + "=" * 60)
print(f"Copied {len(copied)} file(s) into {IMG}/")
print("=" * 60)
for name in sorted(copied):
    print("  ", name)

if missing:
    print("\n" + "=" * 60)
    print(f"{len(missing)} source(s) NOT FOUND — fix these before compiling LaTeX:")
    print("=" * 60)
    for m in missing:
        print("  ", m)
    sys.exit(1)

# ---------- 6. Verify against LaTeX expectations ----------
EXPECTED = [
    "poincare_disk.png",
    "architecture_hypdae_lite.png",
    "curve_best_step.png",
    "curve_epoch_avg.png",
    "curve_per_step.png",
    "curve_hist_loss.png",
    "curve_cummin.png",
    "curve_epoch_bands.png",
    "curve_rolling_avg.png",
    "curve_boxplot.png",
    "curve_improvement.png",
    "curve_fid.png",
    "outputs_curves_init_vs_final.png",
    "outputs_final_train_class1.png",
    "outputs_final_train_class2.png",
    "outputs_final_test_class1.png",
    "outputs_final_test_class2.png",
]
have = set(os.listdir(IMG))
still_missing = [e for e in EXPECTED if e not in have]
if still_missing:
    print("\nStill missing from images/ (LaTeX will fail on these):")
    for m in still_missing:
        print("  ", m)
    sys.exit(2)

print("\n✓ All 17 files that the LaTeX template expects are present in images/")
print("  Next step: pdflatex report.tex (twice) from the project root.")
