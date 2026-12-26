"""
Phase 2 — Computer Vision & Asset Engineering Pipeline
1. OpenCV contour/gutter segmentation for Infinite Manga Page rigs (R-to-L manga reading order)
   -> saves pages_layout.json + annotated QA debug images
2. Unified ink/paper palette normalization (#11100E / #E8E1D1)
3. rembg foreground segmentation + feathering + dilated Telea/NS background inpainting
   for 2.5D Depth-Sliced Hero Panels + pseudo-depth maps
4. Saves QA composite inspection sheets for Gate 2 verification
"""
import json
import os
import cv2
import numpy as np
from PIL import Image
from rembg import remove, new_session

BASE = "/home/antigravity/vagabond_cinema"
PANELS = os.path.join(BASE, "assets/panels")
SLICED = os.path.join(BASE, "assets/sliced")
QA = os.path.join(BASE, "qa")
os.makedirs(SLICED, exist_ok=True)
os.makedirs(QA, exist_ok=True)

TARGET_W, TARGET_H = 1080, 1920
# Story World Palette Lock
INK_DARK = np.array([14, 16, 17], dtype=np.float32)      # BGR for #11100E
PAPER_TONE = np.array([209, 225, 232], dtype=np.float32) # BGR for #E8E1D1


def upscale_and_grade(bgr, target_w=TARGET_W, target_h=TARGET_H, preserve_color=False):
    """Upscale cleanly with Lanczos + gentle ink crispness + unify onto #11100E/#E8E1D1."""
    h, w = bgr.shape[:2]
    # Center-crop to 9:16 aspect before resize so zero distortion
    target_ar = target_w / target_h
    ar = w / h
    if ar > target_ar:
        nw = int(h * target_ar)
        x0 = (w - nw) // 2
        bgr = bgr[:, x0:x0 + nw]
    else:
        nh = int(w / target_ar)
        y0 = (h - nh) // 2
        bgr = bgr[y0:y0 + nh, :]

    up = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    # Gentle luminance normalization -> map shadows to INK_DARK, highlights to PAPER_TONE
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p2, p98 = np.percentile(gray, [2, 97])
    norm = np.clip((gray - p2) / max(1.0, (p98 - p2)), 0.0, 1.0)
    # Slight S-curve for rich deluxe manga print contrast
    norm = np.clip(0.5 + (norm - 0.5) * 1.12, 0.0, 1.0)
    norm = np.power(norm, 0.94)

    # Gentle unsharp mask for razor-sharp ink strokes
    blur = cv2.GaussianBlur(norm, (0, 0), 1.1)
    sharp = np.clip(norm + (norm - blur) * 0.35, 0.0, 1.0)

    if preserve_color:
        # Subtle warm grade blend keeping faint sepia/ink character
        graded = sharp[..., None] * PAPER_TONE + (1.0 - sharp[..., None]) * INK_DARK
        out = cv2.addWeighted(up.astype(np.float32), 0.18, graded, 0.82, 0)
        return np.clip(out, 0, 255).astype(np.uint8)
    else:
        out = sharp[..., None] * PAPER_TONE + (1.0 - sharp[..., None]) * INK_DARK
        return np.clip(out, 0, 255).astype(np.uint8)


def segment_manga_page(name, expected_panels, row_threshold=220, reading_order="rtl"):
    """Detect rectangular manga panel polygons in a graded full page via OpenCV contours."""
    src = cv2.imread(os.path.join(PANELS, f"{name}.jpg"))
    graded = upscale_and_grade(src)
    out_path = os.path.join(SLICED, f"{name}_graded.png")
    cv2.imwrite(out_path, graded)

    gray = cv2.cvtColor(graded, cv2.COLOR_BGR2GRAY)
    # Threshold to isolate dark ink panel boxes vs light washi gutters
    _, binary = cv2.threshold(gray, 192, 255, cv2.THRESH_BINARY_INV)
    # Close tiny gaps along white rain streaks crossing panel frames
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = (TARGET_W * TARGET_H) * 0.06
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h >= min_area and w > 220 and h > 180:
            boxes.append([int(x), int(y), int(w), int(h)])

    # Sort top-to-bottom by row band, then Right-to-Left (Japanese manga order!)
    boxes.sort(key=lambda b: b[1])
    rows = []
    for b in boxes:
        if not rows or abs(b[1] - rows[-1][0][1]) > row_threshold:
            rows.append([b])
        else:
            rows[-1].append(b)
    ordered = []
    for row in rows:
        row.sort(key=lambda b: -b[0] if reading_order == "rtl" else b[0])
        ordered.extend(row)

    # Save QA overlay image
    dbg = graded.copy()
    for i, (x, y, w, h) in enumerate(ordered):
        cv2.rectangle(dbg, (x, y), (x + w, y + h), (30, 32, 184), 6)
        cv2.putText(dbg, f"P{i+1} ({w}x{h})", (x + 18, y + 54),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (30, 32, 184), 4)
    cv2.imwrite(os.path.join(QA, f"layout_{name}.jpg"), dbg, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"[PAGE] {name}: detected {len(ordered)} panels (expected {expected_panels}) -> {ordered}")
    return {
        "image": f"assets/sliced/{name}_graded.png",
        "width": TARGET_W,
        "height": TARGET_H,
        "panels": [
            {
                "index": i + 1,
                "x": x, "y": y, "w": w, "h": h,
                "cx": round(x + w / 2, 1),
                "cy": round(y + h / 2, 1),
            }
            for i, (x, y, w, h) in enumerate(ordered)
        ]
    }


def slice_hero_panel(name, session):
    """2.5D Depth Slicing: rembg foreground cutout + soft alpha edge + dilated Telea background inpaint."""
    src = cv2.imread(os.path.join(PANELS, f"{name}.jpg"))
    graded = upscale_and_grade(src)
    full_path = os.path.join(SLICED, f"{name}_full.png")
    cv2.imwrite(full_path, graded)

    pil_rgb = Image.fromarray(cv2.cvtColor(graded, cv2.COLOR_BGR2RGB))
    fg_pil = remove(pil_rgb, session=session)
    fg_rgba = np.array(fg_pil)  # RGBA

    alpha = fg_rgba[:, :, 3].astype(np.float32) / 255.0
    # Clean tiny dust islands & gently feather edge for zero jagged halo
    alpha_u8 = (alpha * 255).astype(np.uint8)
    _, hard = cv2.threshold(alpha_u8, 45, 255, cv2.THRESH_BINARY)
    # Keep largest connected component(s) > 2% of image area so stray ink drops stay in BG layer
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(hard, connectivity=8)
    clean_mask = np.zeros_like(hard)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] > TARGET_W * TARGET_H * 0.015:
            clean_mask[labels == lbl] = 255

    # Feather alpha gently using original rembg soft matte intersected with dilated clean mask
    keep_zone = cv2.dilate(clean_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    refined_alpha = np.where(keep_zone > 0, alpha, 0.0)
    refined_alpha = cv2.GaussianBlur(refined_alpha, (3, 3), 0.7)
    refined_alpha = np.clip((refined_alpha - 0.06) / 0.88, 0.0, 1.0)

    # Save foreground RGBA (RGB taken from graded image so ink tones match 100%!)
    fg_out = np.zeros((TARGET_H, TARGET_W, 4), dtype=np.uint8)
    fg_out[:, :, :3] = graded  # BGR for cv2
    fg_out[:, :, 3] = (refined_alpha * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(SLICED, f"{name}_fg.png"), fg_out)

    # Background plate: dilate mask slightly and inpaint cleanly so parallax reveals smooth ink/paper wash
    inpaint_mask = cv2.dilate((refined_alpha > 0.25).astype(np.uint8) * 255,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
    # Downscale for faster, smoother watercolor-like background inpainting, then upscale & softly blend
    small_w, small_h = TARGET_W // 2, TARGET_H // 2
    img_s = cv2.resize(graded, (small_w, small_h), interpolation=cv2.INTER_AREA)
    msk_s = cv2.resize(inpaint_mask, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
    bg_s = cv2.inpaint(img_s, msk_s, 11, cv2.INPAINT_TELEA)
    # Soft sumi-wash blur strictly inside the inpainted interior so zero smeared edge artifacts
    bg_blur_s = cv2.GaussianBlur(bg_s, (0, 0), 5.0)
    inner_soft = cv2.GaussianBlur((msk_s > 0).astype(np.float32), (0, 0), 6.0)[..., None]
    bg_s = bg_s.astype(np.float32) * (1.0 - inner_soft * 0.85) + bg_blur_s.astype(np.float32) * (inner_soft * 0.85)
    bg_out = cv2.resize(np.clip(bg_s, 0, 255).astype(np.uint8), (TARGET_W, TARGET_H), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(os.path.join(SLICED, f"{name}_bg.png"), bg_out)

    # Coverage metric
    cov = float((refined_alpha > 0.5).mean() * 100.0)
    print(f"[HERO] {name}: foreground coverage={cov:.1f}%")

    # QA side-by-side triptych: Original | FG on Crimson Matte | Inpainted BG
    matte = np.zeros_like(graded)
    matte[:, :] = (30, 32, 184)  # crimson matte reveals any jagged halos instantly!
    a3 = refined_alpha[..., None]
    fg_qa = np.clip(graded.astype(np.float32) * a3 + matte.astype(np.float32) * (1 - a3), 0, 255).astype(np.uint8)
    strip = np.hstack([
        cv2.resize(graded, (360, 640)),
        cv2.resize(fg_qa, (360, 640)),
        cv2.resize(bg_out, (360, 640)),
    ])
    cv2.imwrite(os.path.join(QA, f"slice_{name}.jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return {"fg": f"assets/sliced/{name}_fg.png", "bg": f"assets/sliced/{name}_bg.png", "full": f"assets/sliced/{name}_full.png", "coverage_pct": round(cov, 1)}


def grade_historical():
    src = cv2.imread(os.path.join(PANELS, "musashi_self_portrait.jpg"))
    if src is None:
        print("[HIST] musashi_self_portrait.jpg missing")
        return
    graded = upscale_and_grade(src, preserve_color=True)
    cv2.imwrite(os.path.join(SLICED, "musashi_historical_graded.png"), graded)
    print("[HIST] Saved musashi_historical_graded.png")


if __name__ == "__main__":
    layout = {}
    layout["page_sekigahara"] = segment_manga_page("page_sekigahara", expected_panels=4, reading_order="rtl")
    layout["page_kyoto_duel"] = segment_manga_page("page_kyoto_duel", expected_panels=3, reading_order="rtl")

    print("[CV] Loading rembg session (u2net)...")
    session = new_session("u2net")
    heroes = {}
    for h in ["hero_musashi_eyes", "hero_ronin_walk", "hero_strike_pose", "hero_stillness_final"]:
        heroes[h] = slice_hero_panel(h, session)

    grade_historical()

    with open(os.path.join(SLICED, "pages_layout.json"), "w") as f:
        json.dump({"pages": layout, "heroes": heroes}, f, indent=2)
    print("[CV] Pipeline complete -> pages_layout.json saved.")
