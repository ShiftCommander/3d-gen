"""2D mask morphology, Gaussian blurs, bilinear sampling, smoothstep, and Voronoi bleed."""
from __future__ import annotations

from collections import deque

import numpy as np
from PIL import Image, ImageFilter


def mask_erode(mask: np.ndarray, iters: int = 1) -> np.ndarray:
    m = mask.copy()
    for _ in range(iters):
        p = np.pad(m, 1, mode="constant", constant_values=False)
        m = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m


def mask_dilate(mask: np.ndarray, iters: int = 1) -> np.ndarray:
    m = mask.copy()
    for _ in range(iters):
        p = np.pad(m, 1, mode="constant", constant_values=False)
        m = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return m


def mask_closing(mask: np.ndarray, iters: int = 1) -> np.ndarray:
    return mask_erode(mask_dilate(mask, iters), iters)


def blur_rgb(arr: np.ndarray, radius: float) -> np.ndarray:
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32)


def blur_gray(arr: np.ndarray, radius: float) -> np.ndarray:
    im = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="L")
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32) / 255.0


def keep_largest_component(fg: np.ndarray) -> np.ndarray:
    h, w = fg.shape
    visited = np.zeros((h, w), dtype=bool)
    best_pixels: list[tuple[int, int]] = []
    ys, xs = np.nonzero(fg)
    # Sample start seeds on a coarse grid to locate components fast
    for y, x in zip(ys[::8], xs[::8]):
        if visited[y, x]:
            continue
        comp: list[tuple[int, int]] = []
        q: deque[tuple[int, int]] = deque([(int(y), int(x))])
        visited[y, x] = True
        while q:
            cy, cx = q.popleft()
            comp.append((cy, cx))
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and fg[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        if len(comp) > len(best_pixels):
            best_pixels = comp
    out = np.zeros((h, w), dtype=bool)
    if best_pixels:
        by, bx = zip(*best_pixels)
        out[np.array(by), np.array(bx)] = True
    return out


def sample_bilinear(img_arr: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    h, w = img_arr.shape[:2]
    x = np.clip(px, 0.0, w - 1.001)
    y = np.clip(py, 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0
    if img_arr.ndim == 3:
        fx = fx[:, None]
        fy = fy[:, None]
    c00 = img_arr[y0, x0]
    c10 = img_arr[y0, x1]
    c01 = img_arr[y1, x0]
    c11 = img_arr[y1, x1]
    return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def voronoi_bleed(img: np.ndarray, valid_mask: np.ndarray, passes: int = 20) -> np.ndarray:
    """Fast multi-pass UV island edge dilation (1px rings up to passes, then power-of-2 jump fill)."""
    out = img.copy()
    valid = valid_mask.copy()
    shifts8 = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    # Exact 1-pixel ring bleeding for crisp seam borders (20px covers 4+ mipmap levels!)
    for _ in range(passes):
        holes = ~valid
        if not np.any(holes):
            return out
        acc = np.zeros_like(out)
        cnt = np.zeros(valid.shape, dtype=np.float32)
        p_out = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
        p_val = np.pad(valid, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        h, w = valid.shape
        for dy, dx in shifts8:
            nv = p_val[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            no = p_out[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            acc += no * nv[:, :, None]
            cnt += nv
        fill = holes & (cnt > 0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill, None]
        valid[fill] = True
    # Fill any remaining distant gutter pixels via multi-scale strides
    for stride in (4, 12, 32):
        holes = ~valid
        if not np.any(holes):
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(valid.shape, dtype=np.float32)
        for dy, dx in ((-stride, 0), (stride, 0), (0, -stride), (0, stride)):
            nv = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
            no = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            acc += no * nv[:, :, None]
            cnt += nv
        fill = holes & (cnt > 0)
        if np.any(fill):
            out[fill] = acc[fill] / cnt[fill, None]
            valid[fill] = True
    return out
