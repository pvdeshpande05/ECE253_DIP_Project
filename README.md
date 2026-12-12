# ECE 253 Project: Improving OCR on Food Labels

Photos of packaging labels are often curved, glossy or unevenly lit, which hurts OCR. This
project corrects three artifacts (**glare**, **curvature**, **shading**) before running
Tesseract, and measures the effect on character error rate (CER). Every artifact alone and
every ordered pair and triple is tested, 16 pipelines per image including the raw baseline.

Project page: see `docs/index.html` (enable GitHub Pages on the `/docs` folder).

## Repository layout

```
label_pipeline.py          the three artifact fixes, OCR and scoring; also a single-image CLI
run_all.py                 runs all 16 pipelines on every image, writes results.xlsx
analysis/summarize_results.py   builds the summary workbook from results.xlsx
data/images/               the 20 label photos to process (<number>_<type>_bad.jpg)
data/ocr_transcriptions/   ground-truth text, one .txt per image
data/reference_photos/     clean reference photos of 14 labels (for viewing only, not used by the code)
results/results.xlsx       output of run_all.py from the code in this repo (all 20 images x 16 pipelines)
results/results_presentation.xlsx          results used in our presentation (see note below)
results/results_summary_presentation.xlsx  summary tables built from the presentation results
docs/index.html            GitHub Pages project page
requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
# plus the Tesseract engine:
#   Ubuntu / Colab:  sudo apt-get install tesseract-ocr
#   macOS:           brew install tesseract
```

## Reproduce the experiments

1. The photos are already in `data/images/` and ground-truth text in `data/ocr_transcriptions/`
   (`12_bottle_bad.jpg` pairs with `12_bottle_bad.txt`).
2. Run all 16 pipelines on every image:

   ```bash
   python run_all.py data/images --truth-dir data/ocr_transcriptions \
       --out results/results.xlsx --save-images results/processed
   ```

   The workbook is saved while running; if you stop and re-run the same command, finished
   rows are skipped. In Google Colab you can also pass `--drive-dir <folder>` to save the
   processed images to Drive (mount Drive first).
3. Build the summary tables:

   ```bash
   python analysis/summarize_results.py results/results.xlsx results/results_summary.xlsx
   ```

## Run one image

```bash
python label_pipeline.py photo.jpg --truth truth.txt --order glare,curvature --save-dir out
python label_pipeline.py photo.jpg --truth truth.txt --all-orders      # try every order
python label_pipeline.py photo.jpg --truth truth.txt --compare         # raw vs processed
```

Useful options: `--no-glare`, `--no-curvature`, `--no-shading` to skip a step;
`--glare-crop X Y W H` to restrict glare removal to the label; `--kernel` for shading
strength; `--left/--right/--center/--radius` to override curvature detection
(by default it is detected from the image alone).

## Method

| Artifact | What it does |
|---|---|
| Glare | Finds saturated, brighter-than-label pixels on a single image, dilates the mask, inpaints (OpenCV Telea) and subtracts the surrounding halo. Skipped if more than 35% of the image would be masked. |
| Curvature | Estimates the cylinder centre and radius from the image alone (spectral-consistency search with a fallback prior), then remaps the label to a flat view. |
| Shading | Estimates the background with morphological closing (kernel 21) and divides it out. |
| OCR and score | Tesseract OEM 1, PSM 6 on a 2x upscaled, Otsu-thresholded image. CER by Levenshtein distance against the ground truth; also allergen and qualifier recall and precision. |

Artifacts can be applied in any order; order can change the result.

## Results

See `results/results_summary_presentation.xlsx` (sheets: Summary, Findings, By product type, By difficulty,
Best per image, Data). In short:

- On most images the fixed pipelines do not beat the raw image; gains are concentrated on
  hard images (high raw CER).
- Pairs of artifacts beat raw on 9 of 20 images, and order mattered in a few image and
  pair cases.
- Three images with raw CER above 1 dominate the means, so the summary also reports results
  without them. With only 20 images (5 per type), treat the patterns as indications.

### Note on the two results files

`results/results.xlsx` was produced by the code in this repo. `results/results_presentation.xlsx`
is the run we used for the presentation slides, made with an earlier version of the curvature
step. Re-running the current code reproduces the presentation numbers exactly for every
pipeline that does not include curvature (100 of 100 rows), but curvature results differ
(only 25 of 220 rows match). The overall picture is similar (pairs of artifacts beat raw on
about 9 to 10 of 20 images), but individual curvature numbers differ. The summary tables
(`results_summary_presentation.xlsx`) describe the presentation run.

## Known limitations

- Curvature detection was validated mainly on synthetic images. It is weaker on small or
  blurred text and can crop too much when the estimated axis is off-centre.
- Glare removal from one image cannot recover text that is completely washed out.
- "Best per image" in the summary uses the ground truth, so it is an upper bound, not a
  deployable method.

## Team

Arpana Bhagyanathan
Deepthi Mutyam
Pranav Deshpande
