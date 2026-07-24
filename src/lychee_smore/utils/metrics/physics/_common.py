import numpy as np
from scipy import ndimage


def collapse_to_od(images):
    """Collapse a (B, C, H, W) batch to per-sample 2D optical-density maps.

    Channels are averaged (the flipbook is treated as a single 2D plane) and
    clamped to [0, 1]. Returns a numpy array of shape (B, H, W).
    """
    return images.mean(dim=1).clamp(0.0, 1.0).detach().cpu().numpy()


def _locate_fire_source(od_map, fire_rel_thresh):
    """Locate the fire source as the intensity-weighted centroid of the bright
    fire blob, rather than a single argmax pixel.

    The fire shows up as a compact bright spot in the optical-density map. A
    lone argmax pixel is fragile: a single noisy peak elsewhere jumps the
    estimate. Instead we threshold at ``fire_rel_thresh * peak``, then keep the
    connected component with the largest *integrated intensity* (mass). A lone
    hot pixel -- even if it is the global peak -- has negligible mass and loses
    to the real fire blob, so isolated specks are rejected. The fire source is
    that blob's intensity-weighted centroid, which uses the whole blob's shape
    and gives a stable, sub-pixel center.

    Returns:
        (row, col) float pixel coordinates of the fire source.
    """
    peak = float(od_map.max())
    # Degenerate frame (flat / all-zero): fall back to the argmax pixel.
    if peak <= 0.0:
        return tuple(float(c) for c in
                     np.unravel_index(np.argmax(od_map), od_map.shape))

    # Threshold relative to the per-frame peak, then pick the connected
    # component carrying the most integrated intensity (mass), so a single
    # bright noise pixel can't win over the extended fire blob.
    bright = od_map >= (fire_rel_thresh * peak)
    labels, n = ndimage.label(bright)
    if n == 0:
        return tuple(float(c) for c in
                     np.unravel_index(np.argmax(od_map), od_map.shape))
    # Integrated OD mass per component (index 0 is background, skipped).
    masses = ndimage.sum_labels(od_map, labels, index=np.arange(1, n + 1))
    peak_label = int(np.argmax(masses)) + 1
    blob = labels == peak_label

    # Intensity-weighted centroid over the blob (weights = OD values).
    weights = np.where(blob, od_map, 0.0)
    total = float(weights.sum())
    if total <= 0.0:
        return tuple(float(c) for c in
                     np.unravel_index(np.argmax(od_map), od_map.shape))
    rows, cols = np.nonzero(blob)
    w = weights[rows, cols]
    row_c = float((rows * w).sum() / total)
    col_c = float((cols * w).sum() / total)
    return (row_c, col_c)
