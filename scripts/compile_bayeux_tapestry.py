#!/usr/bin/env python3
"""Compile authentic Bayeux / HBO 'House of the Dragon' style woven tapestry assets
from Jacques-Louis David's 1787 'The Death of Socrates' (Met CC0 #436105).

Matches the EXACT visual language of the dragon tapestry reference:
- Course, deeply tactile unbleached beige-flax woven basket/tabby linen base
  (unmistakable square warp/weft crossings visible EVERYWHERE — even through dark dye!).
- ZERO Van Gogh 'flow_lic' spaghetti swirls!
- Matte dyed wool/linen tapestry color fill sitting directly on the crisp woven grid,
  harmonized with warm antique parchment patina and lifted charcoal-umber shadows.
- Bold, crisp, raised dark-sepia/charcoal embroidered stem-stitch outlines sitting
  physically ON TOP of the woven cloth (like the dragon's wings, scales & circle).
- 3-channel RGB reveal control map (`socrates_bayeux_map_v5.webp`):
    R: Hero-first organic top/left -> bottom/right progression (figures & arch weave
       FIRST across blank golden linen; stone prison fills softly behind them!)
    G: Woven-cell organic thread-tuft micro-offset (snaps by REAL linen grid cells
       & ragged tuft edges — zero soft brush fade, zero barcode stripes, zero spaghetti!)
    B: Structural edge/hero priority mask (bold embroidered outlines race visibly ahead!).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter, sobel

SEED = 1787
W = 1800
MAP_W = 900
# Coarse tactile burlap/flax weave pitch (in 1800px wide tapestry) — clearly visible on phone!
PITCH = 6.0


def build_coarse_flax_grid(h: int, w: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate authentic coarse woven burlap/linen warp-weft heightfield + cell indices."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Gentle organic hand-loom tension waviness so threads never look sterile/digital
    wy_drift = 0.72 * np.sin(xx * 0.0085 + 0.3) + 0.32 * np.sin(xx * 0.027 + 1.9)
    wx_drift = 0.72 * np.sin(yy * 0.0095 + 1.1) + 0.32 * np.sin(yy * 0.029 + 0.5)

    wy = (yy + wy_drift) / PITCH
    wx = (xx + wx_drift) / PITCH

    iy = np.floor(wy).astype(np.int32)
    ix = np.floor(wx).astype(np.int32)
    fy = wy - iy
    fx = wx - ix

    # Classic over/under plain tabby weave (square cells clearly visible like reference!)
    parity = ((ix + iy) & 1).astype(np.float32)

    # Rounded plump yarn cross-sections with deep crevices between adjacent strands
    weft_c = np.sin(np.pi * fy) ** 0.68
    warp_c = np.sin(np.pi * fx) ** 0.68

    # Alternating over/under height modulation
    over_weft = weft_c * (0.58 + 0.42 * (1.0 - parity) * np.sin(np.pi * fx) ** 0.35)
    over_warp = warp_c * (0.58 + 0.42 * parity * np.sin(np.pi * fy) ** 0.35)
    height = np.maximum(over_weft, over_warp)

    # Hand-spun flax thread thickness variation (natural slubs!)
    row_slub = np.clip(rng.normal(1.0, 0.09, size=int(iy.max()) + 4), 0.78, 1.25).astype(np.float32)
    col_slub = np.clip(rng.normal(1.0, 0.09, size=int(ix.max()) + 4), 0.78, 1.25).astype(np.float32)
    slub = 0.5 * (row_slub[iy] + col_slub[ix])
    height = np.clip(height * slub, 0.0, 1.0)

    # Subtle twisted fiber micro-grain inside every yarn
    twist = 0.045 * np.sin((wx * 3.0 + wy * 2.4) * np.pi) * height
    fiber = gaussian_filter(rng.normal(0.0, 0.038, size=(h, w)).astype(np.float32), sigma=0.55)
    height = np.clip(height + twist + fiber, 0.0, 1.0)

    # Deep crevice ambient occlusion inside the holes between woven crossings
    ao = 0.56 + 0.44 * (height ** 0.72)

    # Grazing warm candlelight normal shading
    gx = sobel(height, axis=1)
    gy = sobel(height, axis=0)
    nx, ny, nz = -gx * 1.45, -gy * 1.45, np.ones_like(height)
    nn = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    lx, ly, lz = -0.46, -0.52, 0.72
    diffuse = 0.68 + 0.40 * np.clip((nx * lx + ny * ly + nz * lz) / nn, 0.0, 1.0)
    hx, hy, hz = lx, ly, lz + 1.0
    hn = np.sqrt(hx * hx + hy * hy + hz * hz)
    spec = (np.clip((nx * hx + ny * hy + nz * hz) / (nn * hn), 0.0, 1.0) ** 12.0) * 0.08
    shade = (ao * diffuse + spec).astype(np.float32)

    return height.astype(np.float32), shade, iy, ix


def build_raw_linen(height: np.ndarray, shade: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Warm golden-beige antique flax burlap/linen matching the House of the Dragon intro."""
    h, w = height.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / max(w - 1, 1)
    yn = yy / max(h - 1, 1)

    # Rich warm candlelit flax-oatmeal base (warmer & earthier than bright paper!)
    base = np.stack([
        214.0 - 16.0 * xn - 10.0 * yn,
        193.0 - 17.0 * xn - 11.0 * yn,
        158.0 - 18.0 * xn - 12.0 * yn,
    ], axis=-1).astype(np.float32)

    # Soft antique age mottling / tea-staining patina
    pat = gaussian_filter(rng.normal(0.0, 1.0, size=(h // 10 + 1, w // 10 + 1)).astype(np.float32), sigma=8.5)
    pat_im = np.array(
        Image.fromarray(np.clip((pat * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    base += ((pat_im / 255.0) - 0.5)[..., None] * np.array([34.0, 28.0, 20.0], dtype=np.float32)

    # Occasional tiny dark flax seed flecks (unmistakable real linen!)
    flecks = (rng.random((h, w)) > 0.9978).astype(np.float32)
    flecks = gaussian_filter(flecks, sigma=0.75)
    base *= (1.0 - np.clip(flecks * 2.8, 0.0, 0.34))[..., None]

    # Subtle woven thread tint shift (deepest crossings slightly warmer umber)
    crevice_tint = np.array([108.0, 86.0, 62.0], dtype=np.float32)
    c_mix = np.clip((0.38 - height) * 1.1, 0.0, 0.25)[..., None]
    base = base * (1.0 - c_mix) + crevice_tint * c_mix

    # Apply physical basket-weave lighting & AO
    out = base * shade[..., None]

    # Subtle warm vignette framing the tapestry
    dx = (xn - 0.5) * 1.35
    dy = (yn - 0.5) * 1.3
    vig = np.clip(1.0 - 0.20 * (dx * dx + dy * dy), 0.72, 1.0)
    out *= vig[..., None]
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def build_embroidered_outlines(
    gray: np.ndarray,
    height: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Crisp, bold, raised dark-sepia/charcoal embroidered stem-stitch outlines
    (matching the dark sewn outlines of the green & gold dragons in the reference!).

    Returns:
      rgba: (h, w, 4) uint8 RGBA outline texture with tiny 3D shadow/rope depth
      edge_strength: (h, w) float32 [0..1] normalized outline prominence
    """
    h, w = gray.shape
    # Multi-scale edge detection catches bold silhouettes AND delicate facial/hand lines
    g1 = gaussian_filter(gray, sigma=1.0)
    e1 = np.hypot(sobel(g1, axis=1), sobel(g1, axis=0))
    e1 = e1 / (np.percentile(e1, 98.2) + 1e-6)

    g2 = gaussian_filter(gray, sigma=2.2)
    e2 = np.hypot(sobel(g2, axis=1), sobel(g2, axis=0))
    e2 = e2 / (np.percentile(e2, 98.0) + 1e-6)

    edge_raw = np.clip(0.68 * e1 + 0.44 * e2, 0.0, 1.4)
    # Suppress faint noisy stone grain while making true figure/arch/fold contours BOLD & clean!
    alpha = np.clip((edge_raw - 0.26) * 1.85, 0.0, 1.0)
    # Slightly thicken major outlines via tiny soft dilation so they read as sewn dark yarn!
    thick = maximum_filter(alpha, size=2)
    alpha = np.clip(0.65 * alpha + 0.35 * gaussian_filter(thick, sigma=0.75), 0.0, 1.0)

    # Organic hand-stitch bumpiness (tiny periodic bead texture along the dark thread)
    stitch_beads = 0.78 + 0.22 * (0.5 + 0.5 * np.sin(np.mgrid[0:h, 0:w][1] * 0.9 + np.mgrid[0:h, 0:w][0] * 0.7))
    noise_wobble = gaussian_filter(rng.normal(1.0, 0.14, size=(h, w)).astype(np.float32), sigma=0.8)
    alpha = np.clip(alpha * stitch_beads * noise_wobble, 0.0, 0.94)

    # Thread slightly settles over linen weave peaks
    alpha *= (0.72 + 0.28 * height)

    # Warm dark espresso-charcoal embroidered yarn (NEVER harsh digital #000!)
    # Slight highlight along upper edge gives true raised cord illusion
    a_shift = np.roll(np.roll(alpha, -1, axis=0), -1, axis=1)
    ridge = np.clip(alpha - a_shift, -0.3, 0.5)
    rgb = np.stack([
        np.clip(38.0 + ridge * 46.0, 18.0, 96.0),
        np.clip(29.0 + ridge * 36.0, 14.0, 74.0),
        np.clip(22.0 + ridge * 26.0, 10.0, 56.0),
    ], axis=-1)

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., :3] = rgb.astype(np.uint8)
    rgba[..., 3] = np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)

    edge_norm = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    return rgba, edge_norm


def build_bayeux_woven_painting(
    rgb: np.ndarray,
    linen_arr: np.ndarray,
    height: np.ndarray,
    shade: np.ndarray,
    outlines_rgba: np.ndarray,
    iy: np.ndarray,
    ix: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply authentic matte mineral/wool tapestry dyes directly onto the coarse flax grid,
    then physically stitch the bold dark embroidered outlines on top!

    ZERO spaghetti LIC swirls — looks literally woven & dyed into burlap/linen
    just like the green & gold dragons in HBO's House of the Dragon intro!
    """
    h, w, _ = rgb.shape
    f = rgb.astype(np.float32)

    # Subtle slight weft-cell quantization (averages tiny pixel noise while preserving razor-sharp faces!)
    f_soft = np.stack([gaussian_filter(f[..., c], sigma=1.15) for c in range(3)], axis=-1)
    gray = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    edges = np.clip(np.hypot(sobel(gray, axis=1), sobel(gray, axis=0)) / 80.0, 0.0, 1.0)[..., None]
    dye = f_soft * (1.0 - edges * 0.60) + f * (edges * 0.60)

    # Harmonize into rich antique Bayeux tapestry pigments (warm mineral crimson, slate, ochre, olive)
    lum = (0.299 * dye[..., 0] + 0.587 * dye[..., 1] + 0.114 * dye[..., 2])[..., None]
    dye = dye * 0.88 + lum * 0.12
    # Crucial: lift dead pitch-black oil background into warm deep umber-slate wool
    # so the crisp square woven linen grid stays CLEARLY visible even in dark shadows!
    warm_floor = np.array([62.0, 50.0, 38.0], dtype=np.float32)
    dye = dye * 0.80 + warm_floor * 0.20
    # Warm golden candlelit museum glow (matches House of the Dragon amber warmth!)
    dye = dye * np.array([1.14, 1.08, 0.98], dtype=np.float32) + np.array([12.0, 8.0, 3.0], dtype=np.float32)

    # Tiny natural dye-lot unevenness per woven weft/warp crossing cell
    n_rows = int(iy.max()) + 4
    n_cols = int(ix.max()) + 4
    row_dye = rng.normal(1.0, 0.025, size=n_rows).astype(np.float32)
    col_dye = rng.normal(1.0, 0.020, size=n_cols).astype(np.float32)
    dye *= (0.5 * (row_dye[iy] + col_dye[ix]))[..., None]

    # Multiply dye physically INTO the coarse woven flax linen (so every warp/weft bump & shadow shows!)
    linen_f = linen_arr.astype(np.float32)
    woven_color = (dye / 255.0) * (linen_f * 1.28)
    # Small fraction of matte raw linen fiber showing inside deep crevices for genuine textile feel
    flax_peek = np.clip((0.28 - height) * 0.90, 0.0, 0.20)[..., None]
    woven = woven_color * (1.0 - flax_peek) + linen_f * flax_peek

    # Add crisp raised dark-espresso embroidered outlines sitting physically ON TOP of the woven cloth!
    out_a = (outlines_rgba[..., 3:4].astype(np.float32) / 255.0) * 0.62
    out_rgb = outlines_rgba[..., :3].astype(np.float32)
    composed = woven * (1.0 - out_a) + out_rgb * out_a

    # Soft vignette matching raw linen
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / max(w - 1, 1)
    yn = yy / max(h - 1, 1)
    dx = (xn - 0.5) * 1.35
    dy = (yn - 0.5) * 1.3
    vig = np.clip(1.0 - 0.16 * (dx * dx + dy * dy), 0.78, 1.0)
    composed *= vig[..., None]

    return np.clip(composed, 0.0, 255.0).astype(np.uint8)


def build_bayeux_reveal_map(
    rgb: np.ndarray,
    edge_norm: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build 3-channel RGB reveal control map (`MAP_W` wide):
    R: Hero-first organic progression Plato(0) -> Disciples(1)
       (figures, robes & arch stitch FIRST over blank linen; dark stone background fills after!)
    G: Woven-cell organic thread-tuft scatter (coarse linen cells snap in with jagged stitched edges —
       ZERO spaghetti, ZERO barcode scanlines, ZERO smooth airbrush fade!)
    B: Bold outline/hero mask (dark embroidered threads visibly grow ahead of the colored fill!).
    """
    full_h, full_w, _ = rgb.shape
    mw = MAP_W
    mh = round(full_h * (mw / full_w))

    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    gray_m = np.array(Image.fromarray(gray.astype(np.uint8)).resize((mw, mh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    edge_m = np.array(Image.fromarray(np.clip(edge_norm * 255, 0, 255).astype(np.uint8)).resize((mw, mh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    yy, xx = np.mgrid[0:mh, 0:mw].astype(np.float32)
    xn = xx / max(mw - 1, 1)
    yn = yy / max(mh - 1, 1)

    # Identify hero figures (brighter clothing/skin OR strong structural contours like the arch)
    lum_soft = gaussian_filter(gray_m, sigma=6.0)
    edge_soft = gaussian_filter(edge_m, sigma=3.5)
    hero_score = np.clip(lum_soft * 1.35 + edge_soft * 0.95, 0.0, 1.0)
    # Distance transform from strong contours so color blooms outward from stitched outlines (like the dragon wings!)
    outline_seed = edge_m > 0.34
    if outline_seed.any():
        dist_from_line = distance_transform_edt(~outline_seed).astype(np.float32)
        dist_norm = np.clip(dist_from_line / 26.0, 0.0, 1.0)
    else:
        dist_norm = np.zeros_like(gray_m)

    # Multi-scale organic billowing embroidery-island noise (breaks straight horizontal/vertical frontier!)
    n_lo = gaussian_filter(rng.normal(0.0, 1.0, size=(mh // 14 + 1, mw // 14 + 1)).astype(np.float32), sigma=2.8)
    n_lo = np.array(Image.fromarray(np.clip((n_lo * 0.45 + 0.5) * 255, 0, 255).astype(np.uint8)).resize((mw, mh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0 - 0.5

    n_mid = gaussian_filter(rng.normal(0.0, 1.0, size=(mh // 5 + 1, mw // 5 + 1)).astype(np.float32), sigma=1.6)
    n_mid = np.array(Image.fromarray(np.clip((n_mid * 0.45 + 0.5) * 255, 0, 255).astype(np.uint8)).resize((mw, mh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0 - 0.5

    # Vertical figure bias: Plato, cupbearer, Socrates & Crito sit across the middle-lower band (y ~ 0.30-0.88)
    # Dark empty stone wall at top-right/bottom fills in slightly right behind the hero figures!
    fig_band = -0.075 * np.exp(-((yn - 0.58) ** 2) / (2 * 0.25 * 0.25))

    # Progression: strongly Plato (0.0) -> Cupbearer -> Socrates -> Crito/Disciples (1.0)
    # with bold hero-first lead so figures literally stitch onto BLANK golden linen first!
    arrival = (
        xn * 0.68
        + n_lo * 0.22
        + n_mid * 0.12
        - 0.14 * hero_score
        + 0.08 * dist_norm
        + fig_band
    )
    p1 = float(np.percentile(arrival, 0.5))
    p99 = float(np.percentile(arrival, 99.5))
    # Map cleanly to [0.06..0.98] so at scrollY=0 (0%) the entire tapestry starts 100% PURE BLANK LINEN!
    r_ch = np.clip((arrival - p1) / max(p99 - p1, 1e-6), 0.0, 1.0)

    # G channel: crisp WOVEN-CELL tuft quantization (matches the coarse 6px linen basket grid!)
    cell_pitch = PITCH * (mw / full_w)  # ~3px in 900w map
    cy_id = np.floor(yy / max(cell_pitch, 1.0)).astype(np.int32)
    cx_id = np.floor(xx / max(cell_pitch, 1.0)).astype(np.int32)
    cell_rand = rng.uniform(0.0, 1.0, size=(int(cy_id.max()) + 4, int(cx_id.max()) + 4)).astype(np.float32)
    cell_val = cell_rand[cy_id, cx_id]
    # Small organic tuft clumping (3-5 cells cluster together like real stitched embroidery tufts!)
    tuft_val = gaussian_filter(cell_val, sigma=1.15)
    tuft_p1, tuft_p99 = float(np.percentile(tuft_val, 1.0)), float(np.percentile(tuft_val, 99.0))
    tuft_norm = np.clip((tuft_val - tuft_p1) / max(tuft_p99 - tuft_p1, 1e-6), 0.0, 1.0)
    g_ch = np.clip(0.58 * tuft_norm + 0.42 * cell_val, 0.0, 1.0)

    # B channel: structural outline/hero prominence (used to race outlines ahead & tint golden ember edge!)
    b_ch = np.clip(0.65 * edge_m + 0.35 * hero_score, 0.0, 1.0)

    return np.clip(np.round(np.stack([r_ch, g_ch, b_ch], axis=-1) * 255.0), 0, 255).astype(np.uint8)


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: compile_bayeux_tapestry.py <input_hd_img> <out_dir>")
        sys.exit(1)

    t0 = time.time()
    in_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    im = Image.open(in_path).convert("RGB")
    ow, oh = im.size
    cx = round(ow * 0.017)
    cy = round(oh * 0.020)
    im = im.crop((cx, cy, ow - cx, oh - cy))

    tw = W
    th = round(im.height * (tw / im.width))
    im = im.resize((tw, th), Image.Resampling.LANCZOS)
    rgb = np.array(im, dtype=np.uint8)
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)

    rng = np.random.default_rng(SEED)

    print(f"[1/4] Weaving coarse tactile flax burlap/linen grid ({tw}x{th}, pitch={PITCH}px)...")
    height, shade, iy, ix = build_coarse_flax_grid(th, tw, rng)
    linen = build_raw_linen(height, shade, rng)
    linen_path = out_dir / "socrates_linen_v5.webp"
    Image.fromarray(linen, mode="RGB").save(linen_path, "WEBP", quality=78, method=6)
    print(f"      -> {linen_path.name} ({linen_path.stat().st_size:,} bytes)")

    print("[2/4] Stitching bold raised dark-espresso embroidered outlines...")
    outlines_rgba, edge_norm = build_embroidered_outlines(gray, height, rng)
    outlines_path = out_dir / "socrates_outlines_v5.webp"
    Image.fromarray(outlines_rgba, mode="RGBA").save(outlines_path, "WEBP", quality=80, method=6)
    print(f"      -> {outlines_path.name} ({outlines_path.stat().st_size:,} bytes)")

    print("[3/4] Dyeing matte Bayeux tapestry pigments onto the coarse woven linen...")
    bayeux = build_bayeux_woven_painting(rgb, linen, height, shade, outlines_rgba, iy, ix, rng)
    bayeux_path = out_dir / "socrates_bayeux_v5.webp"
    Image.fromarray(bayeux, mode="RGB").save(bayeux_path, "WEBP", quality=82, method=6)
    print(f"      -> {bayeux_path.name} ({bayeux_path.stat().st_size:,} bytes)")

    print("[4/4] Building hero-first woven-cell reveal control map...")
    rmap = build_bayeux_reveal_map(rgb, edge_norm, rng)
    rmap_path = out_dir / "socrates_bayeux_map_v5.webp"
    Image.fromarray(rmap, mode="RGB").save(rmap_path, "WEBP", quality=92, method=6)
    print(f"      -> {rmap_path.name} ({rmap_path.stat().st_size:,} bytes)")

    print(f"Done in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
