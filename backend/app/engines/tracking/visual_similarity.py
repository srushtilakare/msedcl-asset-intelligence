"""Multi-evidence visual similarity (exact hash, dHash, SSIM, HSV+edge embedding) for pole deduplication."""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@lru_cache(maxsize=2048)
def _cached_image_signature(path_str: str) -> dict[str, Any] | None:
    p = Path(path_str)
    if not p.is_file():
        return None
    raw_bytes = p.read_bytes()
    if not raw_bytes:
        return None
    md5_hex = hashlib.md5(raw_bytes).hexdigest()

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None

    return compute_array_visual_signature(img, md5_hex=md5_hex)


def compute_array_visual_signature(
    image_bgr: np.ndarray,
    *,
    md5_hex: str | None = None,
) -> dict[str, Any]:
    """Compute perceptual dHash, grayscale SSIM template, and spatial HSV+Sobel feature embedding."""
    gray_small = cv2.resize(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY), (64, 128), interpolation=cv2.INTER_AREA)

    # 64-bit difference hash (9x8 grayscale -> 8x8 horizontal gradients)
    dh_img = cv2.resize(gray_small, (9, 8), interpolation=cv2.INTER_AREA)
    dhash_bits = (dh_img[:, 1:] > dh_img[:, :-1]).astype(np.uint8).flatten()

    # Compact spatial HSV + Sobel orientation pyramid (4 horizontal bands)
    hsv = cv2.cvtColor(cv2.resize(image_bgr, (64, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    parts: list[np.ndarray] = []
    band_h = 32
    for b_idx in range(4):
        y0 = b_idx * band_h
        y1 = y0 + band_h
        band_hsv = hsv[y0:y1, :, :]
        h_hist = cv2.calcHist([band_hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).flatten()
        h_norm = np.linalg.norm(h_hist)
        if h_norm > 0:
            h_hist = h_hist / h_norm

        band_g = gray_small[y0:y1, :].astype(np.float32)
        gx = np.abs(cv2.Sobel(band_g, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(band_g, cv2.CV_32F, 0, 1, ksize=3))
        edge_vec = np.array(
            [
                float(np.mean(gx)),
                float(np.mean(gy)),
                float(np.mean(gx) / max(1e-3, np.mean(gx) + np.mean(gy))),
            ],
            dtype=np.float32,
        )
        parts.append(h_hist.astype(np.float32))
        parts.append(edge_vec)

    emb = np.concatenate(parts)
    e_norm = float(np.linalg.norm(emb))
    if e_norm > 0.0:
        emb = emb / e_norm

    return {
        "md5": md5_hex,
        "dhash_bits": dhash_bits,
        "gray_patch": gray_small.astype(np.float32),
        "embedding": emb,
    }


def _dhash_similarity(bits_a: np.ndarray, bits_b: np.ndarray) -> float:
    hamming = int(np.sum(bits_a != bits_b))
    return max(0.0, 1.0 - (hamming / 64.0))


def _patch_ssim(patch_a: np.ndarray, patch_b: np.ndarray) -> float:
    """Compute SSIM between two aligned 64x128 float32 grayscale crop patches."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_x = float(np.mean(patch_a))
    mu_y = float(np.mean(patch_b))
    var_x = float(np.var(patch_a))
    var_y = float(np.var(patch_b))
    cov_xy = float(np.mean((patch_a - mu_x) * (patch_b - mu_y)))
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    if den <= 0.0 or not math.isfinite(num / den):
        return 0.0
    return max(0.0, min(1.0, num / den))


def compare_visual_signatures(sig_a: dict[str, Any] | None, sig_b: dict[str, Any] | None) -> dict[str, Any]:
    """Compare two visual signatures returning exact hash, pHash/dHash, SSIM, and embedding cosine similarity."""
    if sig_a is None or sig_b is None:
        return {
            "available": False,
            "exact_hash_match": False,
            "perceptual_hash_similarity": 0.0,
            "ssim": 0.0,
            "embedding_similarity": 0.0,
            "combined_visual_similarity": 0.0,
        }
    exact = bool(sig_a.get("md5") and sig_b.get("md5") and sig_a["md5"] == sig_b["md5"])
    if exact:
        return {
            "available": True,
            "exact_hash_match": True,
            "perceptual_hash_similarity": 1.0,
            "ssim": 1.0,
            "embedding_similarity": 1.0,
            "combined_visual_similarity": 1.0,
        }
    phash_sim = _dhash_similarity(sig_a["dhash_bits"], sig_b["dhash_bits"])
    ssim_val = _patch_ssim(sig_a["gray_patch"], sig_b["gray_patch"])
    emb_sim = max(0.0, min(1.0, float(np.dot(sig_a["embedding"], sig_b["embedding"]))))
    combined = 0.25 * phash_sim + 0.35 * ssim_val + 0.40 * emb_sim
    return {
        "available": True,
        "exact_hash_match": False,
        "perceptual_hash_similarity": round(phash_sim, 4),
        "ssim": round(ssim_val, 4),
        "embedding_similarity": round(emb_sim, 4),
        "combined_visual_similarity": round(combined, 4),
    }


def compute_crop_pair_similarity(path_a: str | Path | None, path_b: str | Path | None) -> dict[str, Any]:
    """Compute exact hash, perceptual hash, SSIM, and feature similarity for two saved pole crops."""
    if not path_a or not path_b:
        return compare_visual_signatures(None, None)
    sig_a = _cached_image_signature(str(Path(path_a).resolve()))
    sig_b = _cached_image_signature(str(Path(path_b).resolve()))
    return compare_visual_signatures(sig_a, sig_b)
