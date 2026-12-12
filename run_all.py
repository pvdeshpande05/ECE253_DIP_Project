#!/usr/bin/env python3
"""
run_all.py - run EVERY combination of the three artifacts on every image and
log the results in an Excel workbook.

Combinations per image (16 in total, order matters):
    raw                                   (no processing, the baseline)
    glare | curvature | shading           (each alone: 3)
    every ordered pair                    (6, e.g. glare+curvature, curvature+glare)
    every ordered triple                  (6, e.g. glare+curvature+shading, ...)

Usage (label_pipeline.py must be in the same folder):
    python run_all.py photos/ --truth-dir truths/ --out results.xlsx
    python run_all.py a.png b.png --truth-dir truths/

    photos/        a folder of images (jpg, png, bmp, tif) or single files
    --truth-dir    folder with <image name>.txt (ground truth) per image.
                   If omitted, the truth is looked up next to each image.
                   Images without a truth file are still processed (OCR text is
                   logged) but get no CER.
    --out          Excel file (default results.xlsx). The sheet is saved while
                   the run is going. If the file already exists, finished
                   (image, combination) rows are skipped, so a stopped run can
                   simply be started again with the same command.
    --save-images  folder: also save every processed image (<name>__<combo>.png)
    --drive-dir    Google Drive folder: every processed image is saved there right
                   after it is produced, and results.xlsx is copied there as well
                   (so nothing is lost if the Colab session disconnects). A name
                   like "label_runs" means /content/drive/MyDrive/label_runs; a
                   full path is used as given. In Colab, mount Drive first in a
                   notebook cell:
                       from google.colab import drive; drive.mount('/content/drive')
                   then run:  !python run_all.py photos/ --truth-dir truths/ \
                                  --drive-dir label_runs --out /content/drive/MyDrive/label_runs/results.xlsx
    --glare-crop X Y W H   optional manual label crop applied to every image
    --max-angle, --kernel, --rotate   passed to curvature / shading as in
                   label_pipeline.py (curvature geometry is detected per image)

Workbook sheets
    Results  one row per image x combination: CER, dCER vs raw, S/D/I,
             allergen and qualifier recall/precision, glare % masked, the
             detected curvature centre/radius, time, OCR text.
    Summary  one row per combination, with live formulas (mean CER over all
             images, mean improvement over raw, rank). Excel recalculates it.
    Notes    what each column means.
"""
import argparse
import itertools
import os
import re
import shutil
import sys
import time
import traceback

import cv2
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

import label_pipeline as lp

STEPS = ["glare", "curvature", "shading"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
FONT = "Arial"

COLUMNS = [  # (header, width)
    ("Image", 30), ("Combination", 30), ("No. of artifacts", 10), ("Status", 14),
    ("CER", 9), ("dCER vs raw (pp)", 12), ("Substitutions", 10), ("Deletions", 10),
    ("Insertions", 10), ("Truth chars (N)", 10), ("Allergen recall", 10),
    ("Allergen precision", 10), ("Qualifier recall", 10), ("Qualifier precision", 10),
    ("Glare % masked", 10), ("Curv. center (px)", 10), ("Curv. radius (px)", 10),
    ("Curv. max angle (deg)", 11), ("Curv. mode", 12), ("Time (s)", 8),
    ("Output size", 11), ("OCR text", 80)]
COL = {h: i + 1 for i, (h, _) in enumerate(COLUMNS)}


def all_combinations():
    """raw, then every ordered selection of 1, 2 and 3 artifacts (16 total)."""
    combos = [("raw", [])]
    for k in (1, 2, 3):
        for perm in itertools.permutations(STEPS, k):
            combos.append(("+".join(perm), list(perm)))
    return combos


# ----------------------------------------------------------------- inputs
def find_images(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for f in sorted(os.listdir(p)):
                if os.path.splitext(f)[1].lower() in IMG_EXT:
                    out.append(os.path.join(p, f))
        elif os.path.isfile(p):
            out.append(p)
        else:
            sys.exit(f"not found: {p}")
    if not out:
        sys.exit("no images found")
    return out


def find_truth(image_path, truth_dir):
    stem = os.path.splitext(os.path.basename(image_path))[0]
    base = truth_dir or os.path.dirname(image_path) or "."
    for name in (f"{stem}.txt", f"{stem}_truth.txt", f"{stem}.gt.txt"):
        f = os.path.join(base, name)
        if os.path.isfile(f):
            return open(f, encoding="utf-8").read().strip()
    return None


# ------------------------------------------------------------------ drive
def prepare_drive_dir(path):
    """Resolve --drive-dir to a real folder on the mounted Google Drive."""
    root = "/content/drive/MyDrive"
    if not os.path.isabs(path):
        path = os.path.join(root, path)
    if path.startswith("/content/drive") and not os.path.isdir(root):
        try:                                   # works only inside a notebook kernel
            from google.colab import drive
            drive.mount("/content/drive")
        except Exception:
            pass
        if not os.path.isdir(root):
            sys.exit("Google Drive is not mounted. In a Colab cell run:\n"
                     "    from google.colab import drive; drive.mount('/content/drive')\n"
                     "and start this script again.")
    os.makedirs(path, exist_ok=True)
    return path


def copy_to_drive(src, drive_dir):
    try:
        shutil.copy2(src, os.path.join(drive_dir, os.path.basename(src)))
    except Exception as e:                     # a Drive hiccup must not stop the run
        print(f"  (could not copy {src} to Drive: {e})")


# --------------------------------------------------------------- workbook
def _style_header(ws):
    for c in ws[1]:
        c.font = Font(name=FONT, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="305496")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "C2"


def open_workbook(path):
    """Return (workbook, results sheet, set of finished (image, combo))."""
    if os.path.exists(path):
        wb = load_workbook(path)
        ws = wb["Results"]
        done = set()
        for row in ws.iter_rows(min_row=2, values_only=True):
            if row[0] and row[1] and row[COL["Status"] - 1] == "ok":
                done.add((row[0], row[1]))
        return wb, ws, done
    wb = Workbook()
    ws = wb.active
    ws.title = "Results"
    ws.append([h for h, _ in COLUMNS])
    for i, (_, w) in enumerate(COLUMNS, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    _style_header(ws)
    return wb, ws, set()


def build_summary(wb, combos):
    """(Re)write the Summary and Notes sheets; formulas read the Results sheet."""
    for name in ("Summary", "Notes"):
        if name in wb.sheetnames:
            del wb[name]
    ss = wb.create_sheet("Summary", 1)
    ss.append(["Combination", "No. of artifacts", "Images scored", "Mean CER",
               "Mean dCER vs raw (pp)", "Mean allergen recall",
               "Rank by mean CER (1 = best)"])
    _style_header(ss)
    ss.freeze_panes = "B2"
    n = len(combos)
    r = lambda h: f"Results!${get_column_letter(COL[h])}:${get_column_letter(COL[h])}"
    for i, (name, steps) in enumerate(combos, 2):
        ss.cell(i, 1, name)
        ss.cell(i, 2, len(steps))
        ss.cell(i, 3, f'=COUNTIFS({r("Combination")},$A{i},{r("Status")},"ok",{r("CER")},">=0")')
        ss.cell(i, 4, f'=IFERROR(AVERAGEIFS({r("CER")},{r("Combination")},$A{i},'
                      f'{r("Status")},"ok"),"")')
        ss.cell(i, 5, f'=IFERROR(AVERAGEIFS({r("dCER vs raw (pp)")},{r("Combination")},$A{i},'
                      f'{r("Status")},"ok"),"")')
        ss.cell(i, 6, f'=IFERROR(AVERAGEIFS({r("Allergen recall")},{r("Combination")},$A{i},'
                      f'{r("Status")},"ok"),"")')
        ss.cell(i, 7, f'=IF(D{i}="","",RANK(D{i},$D$2:$D${n + 1},1))')
        ss.cell(i, 4).number_format = "0.000"
        ss.cell(i, 5).number_format = "+0.0;-0.0;0.0"
        ss.cell(i, 6).number_format = "0.00"
    for row in ss.iter_rows(min_row=2):
        for c in row:
            c.font = Font(name=FONT)
    for col, w in zip("ABCDEFG", (30, 11, 11, 11, 14, 14, 16)):
        ss.column_dimensions[col].width = w

    ns = wb.create_sheet("Notes")
    notes = [
        ("Sheet", "Results = one row per image x combination (written while the run goes). "
                  "Summary = formulas over Results."),
        ("Combination", "Artifacts are applied left to right, e.g. curvature+glare = curvature "
                        "first, then glare. raw = no artifact."),
        ("CER", "Character error rate vs the truth text (team's evaluate.py settings, "
                "lower is better). Blank if the image has no truth file."),
        ("dCER vs raw (pp)", "100 x (CER of raw - CER of this combination) for the same image. "
                             "Positive = better than raw. Formula."),
        ("Allergen / qualifier", "Recall and precision of allergen words and of 'contains' / "
                                 "'may contain' (blank if none in the truth)."),
        ("Glare % masked", "Share of pixels the glare step detected (only when glare is in the "
                           "combination). 0 = no glare found."),
        ("Curv. columns", "Cylinder centre / radius / max angle detected automatically for "
                          "that image; mode auto-prior = too little text to measure, "
                          "default guess used."),
        ("Status", "ok, or 'error: ...' (the run continues; error rows are retried on re-run)."),
    ]
    ns.append(["Item", "Meaning"])
    for a, b in notes:
        ns.append([a, b])
    _style_header(ns)
    ns.freeze_panes = None
    ns.column_dimensions["A"].width = 24
    ns.column_dimensions["B"].width = 110
    for row in ns.iter_rows(min_row=2):
        for c in row:
            c.font = Font(name=FONT)
            c.alignment = Alignment(wrap_text=True, vertical="top")


def save(wb, ws, combos, path):
    build_summary(wb, combos)
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{ws.max_row}"
    tmp = path + ".tmp"
    wb.save(tmp)
    os.replace(tmp, path)   # never leave a half-written workbook


_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def add_row(ws, image_name, combo, steps, res):
    row = ws.max_row + 1
    v = [None] * len(COLUMNS)
    v[COL["Image"] - 1] = image_name
    v[COL["Combination"] - 1] = combo
    v[COL["No. of artifacts"] - 1] = len(steps)
    v[COL["Status"] - 1] = res.get("status", "ok")
    sc = res.get("score")
    if sc:
        v[COL["CER"] - 1] = sc["cer"]
        # live formula: raw CER of the same image minus this CER, in points
        e = get_column_letter(COL["CER"])
        a, b = get_column_letter(COL["Image"]), get_column_letter(COL["Combination"])
        v[COL["dCER vs raw (pp)"] - 1] = (
            f'=IF({e}{row}="","",IFERROR(100*(SUMIFS(${e}:${e},${a}:${a},${a}{row},'
            f'${b}:${b},"raw")-{e}{row}),""))')
        v[COL["Substitutions"] - 1] = sc["S"]
        v[COL["Deletions"] - 1] = sc["D"]
        v[COL["Insertions"] - 1] = sc["I"]
        v[COL["Truth chars (N)"] - 1] = sc["N"]
        v[COL["Allergen recall"] - 1] = sc["allergen_recall"]
        v[COL["Allergen precision"] - 1] = sc["allergen_precision"]
        v[COL["Qualifier recall"] - 1] = sc["qualifier_recall"]
        v[COL["Qualifier precision"] - 1] = sc["qualifier_precision"]
    g = res.get("glare")
    if g is not None:
        v[COL["Glare % masked"] - 1] = 100.0 * g["glare_fraction"]
    c = res.get("cyl")
    if c:
        v[COL["Curv. center (px)"] - 1] = c["center"]
        v[COL["Curv. radius (px)"] - 1] = c["radius"]
        v[COL["Curv. max angle (deg)"] - 1] = c["max_angle_deg"]
        v[COL["Curv. mode"] - 1] = c["mode"]
    v[COL["Time (s)"] - 1] = res.get("time")
    v[COL["Output size"] - 1] = res.get("size")
    v[COL["OCR text"] - 1] = _ILLEGAL.sub("", res.get("text", ""))[:32000]
    ws.append(v)
    for i, cell in enumerate(ws[row], 1):
        cell.font = Font(name=FONT)
        if i == COL["OCR text"]:
            cell.alignment = Alignment(wrap_text=False, vertical="top")
    for h, fmt in (("CER", "0.000"), ("dCER vs raw (pp)", "+0.0;-0.0;0.0"),
                   ("Allergen recall", "0.00"), ("Allergen precision", "0.00"),
                   ("Qualifier recall", "0.00"), ("Qualifier precision", "0.00"),
                   ("Glare % masked", "0.00"), ("Curv. center (px)", "0.0"),
                   ("Curv. radius (px)", "0.0"), ("Curv. max angle (deg)", "0.0"),
                   ("Time (s)", "0.0")):
        ws.cell(row, COL[h]).number_format = fmt


# --------------------------------------------------------------------- run
def run_one(image, steps, box, curv, shade, truth):
    cache = {}
    t0 = time.time()
    img = lp.run_steps(image, steps, box, curv, shade, cache)
    text = lp.ocr_image(img)
    res = {"status": "ok", "text": text, "size": f"{img.shape[1]}x{img.shape[0]}",
           "time": time.time() - t0, "img": img}
    if truth is not None:
        res["score"] = lp.score_text(truth, text)
    if "glare" in steps:
        res["glare"] = cache.get("glare")
    if "curvature" in steps:
        res["cyl"] = cache.get("cyl")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="image files and/or folders of images")
    ap.add_argument("--truth-dir")
    ap.add_argument("--out", default="results.xlsx")
    ap.add_argument("--save-images")
    ap.add_argument("--drive-dir", help="save processed images (and results.xlsx) "
                    "to this Google Drive folder as they are produced")
    ap.add_argument("--glare-crop", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--max-angle", type=float, default=None)
    ap.add_argument("--rotate", type=float, default=0.0)
    ap.add_argument("--kernel", type=int, default=21)
    ap.add_argument("--save-every", type=int, default=5,
                    help="write the workbook to disk every N finished rows (default 5)")
    a = ap.parse_args(argv)

    images = find_images(a.images)
    combos = all_combinations()
    curv = dict(left=None, right=None, center=None, radius=None,
                max_angle_deg=a.max_angle, rotate_deg=a.rotate)
    shade = dict(kernel_size=a.kernel)
    wb, ws, done = open_workbook(a.out)
    if a.save_images:
        os.makedirs(a.save_images, exist_ok=True)
    drive_dir = prepare_drive_dir(a.drive_dir) if a.drive_dir else None
    if drive_dir:
        print(f"saving images to Google Drive folder: {drive_dir}")
    n_saved = 0

    total = len(images) * len(combos)
    print(f"{len(images)} images x {len(combos)} combinations = {total} runs "
          f"({len(done)} already in {a.out})")
    since_save, n_no_truth = 0, 0
    try:
        for k, path in enumerate(images, 1):
            name = os.path.basename(path)
            todo = [(c, s) for c, s in combos if (name, c) not in done]
            if not todo:
                print(f"[{k}/{len(images)}] {name}: all done, skipping")
                continue
            image = cv2.imread(path, cv2.IMREAD_COLOR)
            truth = find_truth(path, a.truth_dir)
            if truth is None:
                n_no_truth += 1
            print(f"[{k}/{len(images)}] {name}" + ("" if truth is not None
                                                    else "  (no truth file: no CER)"))
            for combo, steps in todo:
                if image is None:
                    res = {"status": "error: could not read image", "text": ""}
                else:
                    try:
                        res = run_one(image, steps, a.glare_crop, curv, shade, truth)
                    except Exception as e:   # keep going; the row records the error
                        traceback.print_exc()
                        res = {"status": f"error: {type(e).__name__}: {e}"[:200], "text": ""}
                add_row(ws, name, combo, steps, res)
                if res.get("img") is not None:
                    stem = os.path.splitext(name)[0]
                    fname = f"{stem}__{combo.replace('+', '_')}.png"
                    for folder in (a.save_images, drive_dir):
                        if folder and cv2.imwrite(os.path.join(folder, fname), res["img"]):
                            n_saved += 1 if folder == drive_dir else 0
                cer = res.get("score", {}).get("cer")
                print(f"    {combo:<28} " + (f"CER {cer:.3f}" if cer is not None else
                                            res["status"] if res["status"] != "ok" else "ok"))
                since_save += 1
                if since_save >= a.save_every:
                    save(wb, ws, combos, a.out)
                    if drive_dir:
                        copy_to_drive(a.out, drive_dir)
                    since_save = 0
    except KeyboardInterrupt:
        print("\ninterrupted: saving what is finished (run again to resume)")
    finally:
        save(wb, ws, combos, a.out)
        if drive_dir:
            copy_to_drive(a.out, drive_dir)
    if drive_dir:
        print(f"\n{n_saved} images + {os.path.basename(a.out)} saved to Google Drive: {drive_dir}")
    print(f"\nsaved {a.out}" + (f"   ({n_no_truth} image(s) had no truth file)"
                                if n_no_truth else ""))


if __name__ == "__main__":
    main()
