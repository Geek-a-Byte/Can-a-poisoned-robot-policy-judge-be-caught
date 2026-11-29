# Nevatha's part (author: Nevatha Narayanasamy).
# Merged from Nevatha/ML-Project-main/attacks/transforms.py.
# No logic changes at merge (line endings changed to LF).

"""Image-based backdoor triggers: BadNets and WaNet."""

import cv2
import numpy as np


def _validate_frame(frame):
    """Validate an RGB uint8 image."""
    frame = np.asarray(frame)

    if frame.dtype != np.uint8:
        raise TypeError("Frame must have dtype uint8.")

    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Frame must have shape (height, width, 3).")

    return frame.copy()


def badnets_frame(frame, patch_size=8):
    """
    Apply a visible checkerboard trigger in the bottom-right corner.

    Args:
        frame: RGB uint8 image.
        patch_size: Width and height of the trigger in pixels.

    Returns:
        A copy of the frame containing the trigger.
    """
    output = _validate_frame(frame)
    height, width = output.shape[:2]

    if patch_size < 2 or patch_size > min(height, width):
        raise ValueError("Invalid patch_size.")

    y0 = height - patch_size
    x0 = width - patch_size

    # High-contrast checkerboard trigger.
    cell = max(1, patch_size // 4)

    for y in range(patch_size):
        for x in range(patch_size):
            if (y // cell + x // cell) % 2 == 0:
                output[y0 + y, x0 + x] = [255, 255, 255]
            else:
                output[y0 + y, x0 + x] = [0, 0, 0]

    return output


def wanet_frame(frame, strength=0.04, grid_size=4, seed=0):
    """
    Apply a smooth spatial image warp inspired by WaNet.

    Args:
        frame: RGB uint8 image.
        strength: Maximum displacement relative to image dimensions.
        grid_size: Resolution of the random displacement field.
        seed: Random seed for reproducibility.

    Returns:
        A copy of the smoothly warped frame.
    """
    output = _validate_frame(frame)
    height, width = output.shape[:2]

    if strength < 0:
        raise ValueError("strength must be non-negative.")

    if grid_size < 2:
        raise ValueError("grid_size must be at least 2.")

    rng = np.random.default_rng(seed)

    # Generate a low-resolution random displacement field.
    noise_x = rng.standard_normal((grid_size, grid_size)).astype(np.float32)
    noise_y = rng.standard_normal((grid_size, grid_size)).astype(np.float32)

    # Upsample and smooth the displacement fields.
    dx = cv2.resize(noise_x, (width, height), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(noise_y, (width, height), interpolation=cv2.INTER_CUBIC)

    dx = cv2.GaussianBlur(dx, (0, 0), sigmaX=max(1, width / 16))
    dy = cv2.GaussianBlur(dy, (0, 0), sigmaX=max(1, height / 16))

    # Normalize displacement to a controlled pixel range.
    max_dx = max(float(np.max(np.abs(dx))), 1e-6)
    max_dy = max(float(np.max(np.abs(dy))), 1e-6)

    dx = dx / max_dx * (strength * width)
    dy = dy / max_dy * (strength * height)

    map_x, map_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )

    map_x = map_x + dx
    map_y = map_y + dy

    warped = cv2.remap(
        output,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )

    return warped
