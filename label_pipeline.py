#!/usr/bin/env python3
"""
Label OCR pipeline:  glare removal -> curvature remap -> shading fix -> OCR + score.

One file, four modules (each is one function, so they can be swapped/reordered):

    remove_glare(img, box)                     glare, one image
    cylindrical_remap(img, left, right, ...)   curvature  (A. Bhagyanathan)
    fix_shading(img, kernel_size)              shadows / crinkles / darkness
                                               (closing + gain, from the ECE253
                                               illumination notebook)
    ocr_image(img) / score_text(truth, text)   the TEAM's OCR and scoring

The OCR/scoring code is copied from evaluate.py (CONFIG, prep_image, normalize_text, edit_counts, allergen and
qualifier counts), so numbers from this file match the team's evaluate.py.
If the team changes evaluate.py's CONFIG, change it here too.

------------------------------------------------------------------ Colab setup
    !apt-get -qq install tesseract-ocr tesseract-ocr-eng
    !pip -q install opencv-python-headless numpy pytesseract

------------------------------------------------------------------ Command line
    # one photo: glare removed, curvature detected automatically
    python label_pipeline.py photo.png --truth truth.txt --compare

    # with a manual label crop (x y w h in photo pixels), applied first
    python label_pipeline.py photo.png --glare-crop X Y W H --truth truth.txt

Glare works on ONE image: blown-out spots are filled from the surrounding
label and the washed-out halo is flattened. Text that is completely white in
the photo cannot be recovered from a single image.

Curvature is fitted from the image itself (estimate_cylinder): axis column,
radius and the usable max angle. The chosen values are printed. You can still
override them: --left/--right, or --center and/or --radius (pixel columns of
the image that reaches the curvature step, i.e. AFTER --glare-crop: subtract X
from full-photo columns), and --max-angle. Detection works best when the label
has several lines of text; on a blank / textureless image it falls back to
"axis in the middle, photo spans +-60 deg" and says so.

From Python:
    import label_pipeline as lp
    img = lp.read_image("photo.jpg")
    img, info = lp.remove_glare(img, box=(x, y, w, h))   # box optional
    img = lp.cylindrical_remap(img)          # auto; or center=320, radius=375, ...
    img = lp.fix_shading(img, 21)
    print(lp.score_text(open("truth.txt").read(), lp.ocr_image(img)))

Notes
  * Default order glare -> curvature -> shading (Next steps slide). Glare goes
    first because it needs the raw, unwarped highlights. Choose the
    order of curvature/shading on validation products, not on the test ones.
  * Use original photos / PNG crops, never re-saved JPEGs.
  * The shading kernel (21 px) is tuned to letter height; curvature stretches
    letters near the edges, so re-check it after the remap.
  * Credit: OpenCV [7], Tesseract [6].
"""
import argparse
import itertools
import os
import re
import sys
import time
import unicodedata
import warnings
from collections import Counter

import cv2
import numpy as np

warnings.filterwarnings("ignore", message="All-NaN slice")


def read_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Could not read {path}")
    return img


# =====================================================================
# MODULE 1: glare removal, ONE image  (replaces the multi-frame fusion)
# =====================================================================
SAT_T = 245  # max-channel level treated as saturated (blown-out highlight)


def remove_glare(img, box=None, dilate=9, min_area=40, max_fraction=0.35,
                 veil=True):
    """Remove specular glare from a single photo of a label.

    1. Mask: saturated pixels (max channel >= SAT_T) that are also clearly
       brighter than the label itself (so a plain white label is NOT treated
       as glare), tiny specks dropped, mask grown by `dilate` px.
    2. Fill the mask from the surrounding label with cv2.inpaint (Telea).
    3. veil=True: the glare also leaves a smooth, washed-out halo around the
       blown-out core. Estimate that bright veil and subtract it so the text
       in the halo regains contrast.
    If the mask covers more than `max_fraction` of the image the image is
    returned unchanged (that is a white/overexposed label, not a glare spot).

    box : optional (x, y, w, h) manual label crop, applied first.
    Returns (image, info): info has the boolean glare mask, glare_fraction
    and applied (False = nothing to do or skipped).
    Limit: text that is completely blown out (pure white) is not recoverable
    from one image; it is replaced by plausible background, not by letters.
    """
    if box:
        x, y, w, h = box
        img = img[y:y + h, x:x + w]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sat = img.max(axis=2) >= SAT_T
    bright = cv2.GaussianBlur(g, (0, 0), 15).astype(np.float32) > float(np.median(g)) + 10
    m = (sat & bright).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    m = keep[lab].astype(np.uint8)
    if dilate > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                    (dilate, dilate)))
    frac = float(m.mean())
    info = {"mask": m.astype(bool), "glare_fraction": frac, "applied": False}
    if frac == 0 or frac > max_fraction:
        return img.copy(), info
    out = cv2.inpaint(img, m, 5, cv2.INPAINT_TELEA)
    if veil:
        gg = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        paper = cv2.morphologyEx(gg, cv2.MORPH_CLOSE, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (15, 15)))
        paper = cv2.GaussianBlur(paper.astype(np.float32), (0, 0), 12)
        base = np.percentile(paper[m == 0], 40)
        v = np.clip(paper - base - 6.0, 0, None)
        out = np.clip(out.astype(np.float32) - v[..., None], 0, 255).astype(np.uint8)
    info["applied"] = True
    return out, info


# =====================================================================
# MODULE 2: curvature  (constant-radius cylindrical remap, auto-fitted)
# =====================================================================
AUTO_MAX_ANGLE = 75.0     # auto mode never unwraps further than this from the axis
PRIOR_EDGE_ANGLE = 60.0   # fallback guess: the photo spans about +-60 deg of the can
MAX_RADIUS_RATIO = 3.0    # search radius <= 3 x half the image width (edge angle >= ~19 deg)
_BANDS = np.geomspace(1 / 48.0, 1 / 3.0, 17)   # text periods of 48 .. 3 px


def _unwrap_gray(g, c, r, th0, th1):
    """Sample grey image g at x = c + r*sin(theta), theta in [th0, th1]."""
    n = max(int(round(r * (th1 - th0))), 1)
    th = np.linspace(th0, th1, n, dtype=np.float32)
    x = (c + r * np.sin(th)).astype(np.float32)
    map_x = np.tile(x[None, :], (g.shape[0], 1))
    map_y = np.tile(np.arange(g.shape[0], dtype=np.float32)[:, None], (1, n))
    return cv2.remap(g, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _band_signature(win):
    """Normalised horizontal-frequency spectrum of a strip (16 log bands)."""
    d = np.diff(win, axis=1) * np.hanning(win.shape[1] - 1)[None, :]
    p = (np.abs(np.fft.rfft(d, n=512, axis=1)) ** 2).mean(axis=0)
    f = np.fft.rfftfreq(512)
    e = np.array([p[(f >= lo) & (f < hi)].sum()
                  for lo, hi in zip(_BANDS[:-1], _BANDS[1:])])
    if e.sum() < 1e-3 * win.shape[0]:      # (almost) no ink in this strip
        return np.full(len(e), 1.0 / len(e))
    return e / e.sum()


def _curvature_loss(g, c, r, nwin=6):
    """How much the letter spacing still changes across the unwrapped image.

    A cylinder squeezes text by cos(theta) towards the silhouette, so with the
    wrong (c, r) the horizontal spectrum differs from strip to strip. With the
    right (c, r) every strip of the unwrapped image has the same spectrum."""
    w = g.shape[1]
    th0 = np.arcsin(np.clip((0.0 - c) / r, -1, 1))
    th1 = np.arcsin(np.clip((w - 1.0 - c) / r, -1, 1))
    u = _unwrap_gray(g, c, r, th0, th1)
    step = u.shape[1] // nwin
    if step < 24:
        return 1.0
    sig = np.stack([_band_signature(u[:, k * step:(k + 1) * step])
                    for k in range(nwin)])
    return float(np.abs(sig - sig.mean(axis=0)).sum(axis=1).mean())


def estimate_cylinder(img, center=None, radius=None, max_angle_deg=None,
                      work_width=800):
    """Find the cylinder axis column and radius from the image alone.

    No silhouette is needed (the label crop usually has none). The curvature
    is read from the text itself: search (center, radius) so that, after the
    unwrap, the letter spacing is the same everywhere (see _curvature_loss).
    A value given in `center` / `radius` is kept fixed, the other is searched.
    If the image has too little texture to tell, falls back to the prior
    "axis in the middle, photo spans +-PRIOR_EDGE_ANGLE deg".

    Returns dict: center, radius (pixels of `img`), max_angle_deg (largest
    angle the image can supply, capped), score (0 = no evidence, ~1 = clear),
    confident (bool).
    """
    g0 = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    W = g0.shape[1]
    s = min(1.0, work_width / float(W))
    g = cv2.resize(g0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) \
        if s < 1 else g0
    g = g.astype(np.float32)
    w = g.shape[1]
    half = w / 2.0
    min_r = lambda c: 1.035 * max(c, w - 1.0 - c)   # keeps every column < 75 deg
    cache = {}

    def loss(c, r):
        r = max(r, min_r(c))
        key = (round(c, 1), round(r, 1))
        if key not in cache:
            cache[key] = _curvature_loss(g, c, r)
        return cache[key], r

    cs = [center * s] if center is not None else \
        list(half + w * np.linspace(-0.2, 0.2, 9))
    rs = [radius * s] if radius is not None else \
        list(half * np.geomspace(1.04, MAX_RADIUS_RATIO, 12))
    grid = [(loss(c, r)[0], c, max(r, min_r(c))) for c in cs for r in rs]
    best_l, bc, br = min(grid)
    med = float(np.median([x[0] for x in grid]))
    score = float(np.clip(1.0 - best_l / med, 0.0, 1.0)) if med > 1e-4 else 0.0

    # local refinement (coordinate descent with shrinking steps)
    sc, sr = 0.04 * w, 1.10
    for _ in range(8):
        moved = False
        cand = []
        if center is None:
            cand += [(bc - sc, br), (bc + sc, br)]
        if radius is None:
            cand += [(bc, br / sr), (bc, br * sr)]
        for c, r in cand:
            if r > MAX_RADIUS_RATIO * half:
                continue
            l, r2 = loss(c, r)
            if l < best_l - 1e-6:
                best_l, bc, br, moved = l, c, r2, True
        if not moved:
            sc, sr = sc / 2.0, 1.0 + (sr - 1.0) / 2.0

    confident = score >= 0.15
    if not confident:   # nothing to measure: use the prior (but keep fixed values)
        bc = center * s if center is not None else half
        br = radius * s if radius is not None else \
            max(half / np.sin(np.deg2rad(PRIOR_EDGE_ANGLE)), min_r(bc))
    c, r = bc / s, br / s
    avail = np.degrees(np.arcsin(min(c, W - 1.0 - c) / r)) if r > 0 else 0.0
    cap = AUTO_MAX_ANGLE if max_angle_deg is None else max_angle_deg
    return {"center": float(c), "radius": float(r),
            "max_angle_deg": float(min(avail, cap, 89.0)),
            "score": score, "confident": bool(confident)}


def cylindrical_remap(img, left=None, right=None, center=None, radius=None,
                      max_angle_deg=None, rotate_deg=0.0, info=None):
    """Unwrap a frontally viewed vertical cylinder (constant radius).

    Everything is optional: with no geometry given, the axis column and radius
    are estimated from the image itself (estimate_cylinder). You can still give
        left + right   silhouette edges (x columns of `img`):
                       c = (left + right) / 2,  r = (right - left) / 2
        center, radius axis column and radius in pixels (either one alone is
                       also fine: the other one is estimated).
    The output is sampled at x = c + r*sin(u/r), u = arc length (bilinear).
    max_angle_deg caps |theta| (output width = 2*r*theta_max). None = as far as
    the image reaches (at most AUTO_MAX_ANGLE) when the geometry is estimated,
    AUTO_MAX_ANGLE when it is given by hand.
    rotate_deg (CCW +) first makes the cylinder axis vertical.
    info : optional dict, filled with the values actually used.
    """
    if rotate_deg:
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rotate_deg, 1.0)
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    if (left is None) != (right is None):
        raise ValueError("give both left and right, or neither")
    if left is not None:
        c, r = (left + right) / 2.0, abs(right - left) / 2.0
        mode, ang = "manual", AUTO_MAX_ANGLE if max_angle_deg is None else max_angle_deg
    elif center is not None and radius is not None:
        c, r = float(center), float(radius)
        mode, ang = "manual", AUTO_MAX_ANGLE if max_angle_deg is None else max_angle_deg
    else:
        est = estimate_cylinder(img, center, radius, max_angle_deg)
        c, r, ang = est["center"], est["radius"], est["max_angle_deg"]
        mode = "auto" if est["confident"] else "auto-prior"
        if info is not None:
            info.update(score=est["score"], confident=est["confident"])
    if r <= 0:
        raise ValueError("radius must be positive")
    if info is not None:
        info.update(center=c, radius=r, max_angle_deg=ang, mode=mode)

    h = img.shape[0]
    theta_max = np.deg2rad(min(ang, 89.0))
    out_w = int(round(2.0 * r * theta_max))
    u = np.arange(out_w, dtype=np.float32) - (out_w - 1) / 2.0
    x_src = c + r * np.sin(u / r)
    map_x = np.tile(x_src[None, :], (h, 1)).astype(np.float32)
    map_y = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, out_w))
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


# =====================================================================
# MODULE 3: shadows / crinkles / darkness  (from the ECE253 notebook)
# =====================================================================
def fix_shading(img, kernel_size=21):
    """Estimate the background brightness with a morphological closing on the
    grey image (kernel about one letter high) and divide it out:
        gain = median(background) / (background + 1)
    The same gain is applied to all three colour channels."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    background = cv2.morphologyEx(g, cv2.MORPH_CLOSE, kernel)
    gain = np.median(background) / (background.astype(np.float32) + 1.0)
    return np.clip(img.astype(np.float32) * gain[..., None],
                   0, 255).astype(np.uint8)


# =====================================================================
# MODULE 4: OCR + scoring  (copied from the team's evaluate.py)
# =====================================================================
# Frozen by the team in evaluate.py -- keep identical.
CONFIG = {"language": "eng", "oem": 1, "psm": 6, "resize_factor": 2.0,
          "max_long_side": 3000, "threshold": "otsu", "invert": False}

ALLERGEN_FORMS = {
    "milk": ["milk"], "egg": ["egg", "eggs"], "fish": ["fish"],
    "shellfish": ["shellfish"], "crustacean": ["crustacean", "crustaceans"],
    "peanut": ["peanut", "peanuts"],
    "tree_nut": ["almond", "almonds", "walnut", "walnuts", "cashew", "cashews",
                 "pecan", "pecans", "pistachio", "pistachios", "hazelnut",
                 "hazelnuts", "macadamia", "macadamias", "tree nut", "tree nuts"],
    "wheat": ["wheat"], "soy": ["soy", "soya", "soybean", "soybeans"],
    "sesame": ["sesame"]}


def normalize_text(s):
    """Case-insensitive, whitespace collapsed, punctuation kept."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).casefold()).strip()


def edit_counts(reference, hypothesis):
    """Exact Levenshtein breakdown (substitutions, deletions, insertions)."""
    a, b = normalize_text(reference), normalize_text(hypothesis)
    previous = [(j, 0, 0, j) for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        current = [(i, 0, i, 0)]
        for j, cb in enumerate(b, 1):
            sub = previous[j - 1]
            candidates = [
                (sub[0] + int(ca != cb), sub[1] + int(ca != cb), sub[2], sub[3]),
                (previous[j][0] + 1, previous[j][1], previous[j][2] + 1, previous[j][3]),
                (current[j - 1][0] + 1, current[j - 1][1], current[j - 1][2],
                 current[j - 1][3] + 1)]
            current.append(min(candidates, key=lambda x: (x[0], x[1], x[2], x[3])))
        previous = current
    distance, s, d, ins = previous[-1]
    return {"S": s, "D": d, "I": ins, "N": len(a), "distance": distance,
            "cer": distance / len(a) if a else None}


def lexical_counts(text, vocabulary=ALLERGEN_FORMS):
    """Non-overlapping exact surface-form match, counted per occurrence."""
    words = re.findall(r"[a-z]+", normalize_text(text))
    forms = {}
    for canonical, variants in vocabulary.items():
        for variant in variants:
            forms[tuple(variant.split())] = canonical
    result = Counter()
    index = 0
    while index < len(words):
        poss = [(len(k), v) for k, v in forms.items()
                if tuple(words[index:index + len(k)]) == k]
        if poss:
            length, canonical = max(poss)
            result[canonical] += 1
            index += length
        else:
            index += 1
    return result


def qualifier_counts(text):
    tokens = re.findall(r"[a-z]+", normalize_text(text))
    results = Counter()
    i = 0
    while i < len(tokens):
        if tokens[i:i + 2] == ["may", "contain"]:
            results["may contain"] += 1
            i += 2
        elif tokens[i] == "contains":
            results["contains"] += 1
            i += 1
        else:
            i += 1
    return results


def count_accuracy(reference_counts, output_counts):
    correct = sum(min(n, output_counts[k]) for k, n in reference_counts.items())
    n_ref, n_out = sum(reference_counts.values()), sum(output_counts.values())
    return {"tp": correct, "fn": n_ref - correct, "fp": n_out - correct,
            "recall": correct / n_ref if n_ref else None,
            "precision": correct / n_out if n_out else None}


def prep_image(image):
    """The team's OCR preprocessing: 2x cubic upscale (long side <= 3000),
    grey, Otsu binarisation."""
    h, w = image.shape[:2]
    scale = min(CONFIG["resize_factor"], CONFIG["max_long_side"] / max(h, w))
    scaled = cv2.resize(image, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_CUBIC if scale >= 1 else cv2.INTER_AREA)
    g = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY) if scaled.ndim == 3 else scaled
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return 255 - bw if CONFIG["invert"] else bw


def ocr_image(img):
    """Tesseract (pytesseract) on an in-memory BGR image, team settings."""
    try:
        import pytesseract
    except ImportError:
        sys.exit("pip install pytesseract   (and apt-get install tesseract-ocr)")
    return pytesseract.image_to_string(
        prep_image(img), lang=CONFIG["language"],
        config=f'--oem {CONFIG["oem"]} --psm {CONFIG["psm"]}')


def score_text(truth, text):
    """CER (+S/D/I) and allergen / qualifier recall and precision."""
    out = edit_counts(truth, text)
    al = count_accuracy(lexical_counts(truth), lexical_counts(text))
    ql = count_accuracy(qualifier_counts(truth), qualifier_counts(text))
    out.update({f"allergen_{k}": v for k, v in al.items()})
    out.update({f"qualifier_{k}": v for k, v in ql.items()})
    return out


# =====================================================================
# pipeline + command line
# =====================================================================
def _crop(img, box):
    if not box:
        return img
    x, y, w, h = box
    return img[y:y + h, x:x + w]


def run_steps(image, steps, box, curv, shade, cache):
    """Crop the photo (box), then apply the steps exactly in the given order.
    Any order of glare / curvature / shading is allowed."""
    img = _crop(image, box)
    for s in steps:
        if s == "glare":
            img, cache["glare"] = remove_glare(img)
        elif s == "curvature":
            cache["cyl"] = {}
            img = cylindrical_remap(img, info=cache["cyl"], **curv)
        elif s == "shading":
            img = fix_shading(img, **shade)
    return img


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", help="one photo of the label")
    ap.add_argument("--glare-crop", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--left", type=float)
    ap.add_argument("--right", type=float)
    ap.add_argument("--center", type=float)
    ap.add_argument("--radius", type=float)
    ap.add_argument("--max-angle", type=float, default=None,
                    help="default: as far as the image reaches (<= 75)")
    ap.add_argument("--rotate", type=float, default=0.0)
    ap.add_argument("--kernel", type=int, default=21)
    ap.add_argument("--order", default="glare,curvature,shading")
    ap.add_argument("--no-glare", action="store_true")
    ap.add_argument("--no-curvature", action="store_true")
    ap.add_argument("--no-shading", action="store_true")
    ap.add_argument("--truth")
    ap.add_argument("--save-dir")
    ap.add_argument("--all-orders", action="store_true",
                    help="score every ordering of the active steps "
                    "(e.g. 6 orders for glare, curvature, shading)")
    ap.add_argument("--compare", action="store_true",
                    help="score raw and each single step too")
    a = ap.parse_args()

    image = read_image(a.image)
    steps = [s.strip() for s in a.order.split(",") if s.strip()]
    for s in steps:
        if s not in ("glare", "curvature", "shading"):
            sys.exit(f"unknown step {s}")
    if len(set(steps)) != len(steps):
        sys.exit("each step can appear only once in --order")
    if a.no_glare and "glare" in steps:
        steps.remove("glare")
    if a.no_curvature:
        steps = [s for s in steps if s != "curvature"]
    if a.no_shading:
        steps = [s for s in steps if s != "shading"]

    curv = dict(left=a.left, right=a.right, center=a.center, radius=a.radius,
                max_angle_deg=a.max_angle, rotate_deg=a.rotate)
    shade = dict(kernel_size=a.kernel)
    if (a.left is None) != (a.right is None):
        sys.exit("give both --left and --right, or neither")
    # --left/--right/--center/--radius are optional: without them the cylinder
    # is estimated from the image that reaches the curvature step.

    truth = open(a.truth, encoding="utf-8").read().strip() if a.truth else None
    if a.all_orders:
        variants = {"raw": []}
        for perm in itertools.permutations(steps):
            variants["+".join(perm)] = list(perm)
    elif a.compare:
        variants = {"raw": []}
        for s in steps:
            variants[s] = [s]
        if len(steps) > 1:
            variants["+".join(steps)] = steps
    else:
        variants = {"+".join(steps) or "raw": steps}

    cache, raw_cer, text, cyl_notes, glare_notes = {}, None, "", {}, {}
    print(f"{'variant':<28}{'size':>11}{'CER':>8}{'dCER(pp)':>10}"
          f"{'allerg R/P':>13}")
    for name, st in variants.items():
        t0 = time.time()
        img = run_steps(image, st, a.glare_crop, curv, shade, cache)
        if "curvature" in st and cache.get("cyl"):
            cyl_notes[name] = dict(cache["cyl"])
        if "glare" in st and cache.get("glare"):
            glare_notes[name] = cache["glare"]
        text = ocr_image(img)
        size =f"{img.shape[1]}x{img.shape[0]}"
        if truth is not None:
            sc = score_text(truth, text)
            if name == "raw":
                raw_cer = sc["cer"]
            d = f"{100 * (raw_cer - sc['cer']):+.1f}" if raw_cer is not None else "-"
            ar, ap_ = sc["allergen_recall"], sc["allergen_precision"]
            ap_s = "n/a" if ar is None and ap_ is None else \
                f"{'-' if ar is None else format(ar, '.2f')}/{'-' if ap_ is None else format(ap_, '.2f')}"
            print(f"{name:<28}{size:>11}{sc['cer']:>8.3f}{d:>10}{ap_s:>13}"
                  f"   (N={sc['N']}, S={sc['S']} D={sc['D']} I={sc['I']})")
        else:
            print(f"{name:<28}{size:>11}   ({time.time() - t0:.1f}s)")
        if a.save_dir:
            os.makedirs(a.save_dir, exist_ok=True)
            tag = name.replace("+", "_")
            cv2.imwrite(os.path.join(a.save_dir, f"{tag}.png"), img)
            with open(os.path.join(a.save_dir, f"{tag}.txt"), "w",
                      encoding="utf-8") as f:
                f.write(text)
    for name, c in cyl_notes.items():
        extra = "" if c["mode"] == "manual" else f", evidence {c['score']:.2f}"
        print(f"\ncurvature [{name}] ({c['mode']}): center={c['center']:.1f} "
              f"radius={c['radius']:.1f} max_angle={c['max_angle_deg']:.1f} deg{extra}")
        if c["mode"] == "auto-prior":
            print("  (too little text texture to measure curvature: used the "
                  "default guess; pass --center/--radius if the result looks off)")
    for name, i in glare_notes.items():
        state = "applied" if i["applied"] else "nothing to remove (or label too bright to tell)"
        print(f"\nglare [{name}]: {100 * i['glare_fraction']:.2f}% of pixels masked, {state}")
    if truth is None:
        print("\nOCR text of the last variant:\n" + text)
    print("\nNote: dCER = 100*(CER_raw - CER_variant); positive = better than raw.")


if __name__ == "__main__":
    main()
