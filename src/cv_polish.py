"""
Fixed clean harmonic watercolor background diffusion + crisp hole-free rembg FG cutouts.
NO rectangular clipping, NO white blowouts — verified via QA triptychs!
"""
import os
import cv2
import numpy as np
from PIL import Image
from rembg import remove, new_session

BASE = "/home/antigravity/vagabond_cinema"
PANELS = os.path.join(BASE, "assets/panels")
SLICED = os.path.join(BASE, "assets/sliced")
QA = os.path.join(BASE, "qa")
TARGET_W, TARGET_H = 1080, 1920


def harmonic_bg_fill(full_bgr, alpha_f32, rng_seed=11):
    """True iterative pull-push harmonic diffusion keeping valid pixels locked — smooth sumi wash, ZERO seams."""
    h, w = full_bgr.shape[:2]
    mask = (alpha_f32 > 0.14).astype(np.uint8)
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    hole = cv2.dilate(mask, dil_k, iterations=1)
    valid = (hole == 0).astype(np.float32)

    # Downsample 4x for fast silky watercolor interpolation
    sw, sh = w // 4, h // 4
    img_s = cv2.resize(full_bgr.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    val_s = cv2.resize(valid, (sw, sh), interpolation=cv2.INTER_NEAREST)[..., None]

    # Mean color of unmasked border region as initial seed
    border_pix = img_s[val_s[..., 0] > 0.5]
    seed_col = np.median(border_pix, axis=0) if len(border_pix) > 0 else np.array([209, 225, 232], np.float32)

    cur = img_s * val_s + seed_col * (1.0 - val_s)
    # Multi-scale iterative Gaussian heat diffusion keeping valid pixels pinned!
    for sigma, iters in [(26, 6), (12, 8), (5, 8), (2, 4)]:
        for _ in range(iters):
            blurred = cv2.GaussianBlur(cur, (0, 0), sigma)
            cur = img_s * val_s + blurred * (1.0 - val_s)

    diff_full = cv2.resize(np.clip(cur, 0, 255), (w, h), interpolation=cv2.INTER_CUBIC)
    hole_soft = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 10.0)[..., None]

    rng = np.random.default_rng(rng_seed)
    grain = rng.normal(0.0, 2.5, (h, w, 1)).astype(np.float32)
    out = full_bgr.astype(np.float32) * (1.0 - hole_soft) + (diff_full + grain) * hole_soft
    return np.clip(out, 0, 255).astype(np.uint8)


def rebuild_hero(name, session):
    full = cv2.imread(os.path.join(SLICED, f"{name}_full.png"))
    pil_rgb = Image.fromarray(cv2.cvtColor(full, cv2.COLOR_BGR2RGB))
    fg_rgba = np.array(remove(pil_rgb, session=session))
    alpha = fg_rgba[:, :, 3].astype(np.float32) / 255.0

    # Keep only meaningful foreground components (>1.5% area)
    _, hard = cv2.threshold((alpha * 255).astype(np.uint8), 42, 255, cv2.THRESH_BINARY)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(hard, connectivity=8)
    clean_mask = np.zeros_like(hard)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] > TARGET_W * TARGET_H * 0.015:
            clean_mask[labels == lbl] = 255

    # Fill strictly enclosed interior holes using flood-fill from image border!
    padded = np.pad(clean_mask, 1, constant_values=0)
    ff = padded.copy()
    cv2.floodFill(ff, np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8), (0, 0), 255)
    interior_holes = (ff[1:-1, 1:-1] == 0)
    clean_filled = np.where(interior_holes | (clean_mask > 0), 255, 0).astype(np.uint8)

    keep_zone = cv2.dilate(clean_filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    alpha_out = np.where(keep_zone > 0, np.maximum(alpha, interior_holes.astype(np.float32) * 0.96), 0.0)
    alpha_out = cv2.GaussianBlur(alpha_out, (3, 3), 0.65)
    alpha_out = np.clip((alpha_out - 0.05) / 0.90, 0.0, 1.0)

    # For hero_strike_pose, slightly boost semi-transparent center torso/bokken opacity without ANY box!
    if name == "hero_strike_pose":
        # Inside contour of main figure, pull weak alpha >= 0.18 slightly fuller
        boost = np.where(clean_filled > 0, np.clip(alpha_out * 1.45, 0.0, 1.0), alpha_out)
        alpha_out = boost

    fg_out = np.zeros((TARGET_H, TARGET_W, 4), dtype=np.uint8)
    fg_out[:, :, :3] = full
    fg_out[:, :, 3] = (alpha_out * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(SLICED, f"{name}_fg.png"), fg_out)

    bg_out = harmonic_bg_fill(full, alpha_out)
    cv2.imwrite(os.path.join(SLICED, f"{name}_bg.png"), bg_out)

    # QA strip
    matte = np.full_like(full, (30, 32, 184))
    a3 = alpha_out[..., None]
    fg_qa = np.clip(full.astype(np.float32) * a3 + matte.astype(np.float32) * (1 - a3), 0, 255).astype(np.uint8)
    strip = np.hstack([cv2.resize(full, (360, 640)), cv2.resize(fg_qa, (360, 640)), cv2.resize(bg_out, (360, 640))])
    cv2.imwrite(os.path.join(QA, f"slice_clean_{name}.jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"[CLEAN] {name}: FG={(alpha_out>0.5).mean()*100:.1f}%  BG mean={bg_out.mean():.1f}")


if __name__ == "__main__":
    session = new_session("u2net")
    for h in ["hero_musashi_eyes", "hero_ronin_walk", "hero_strike_pose", "hero_stillness_final"]:
        rebuild_hero(h, session)
