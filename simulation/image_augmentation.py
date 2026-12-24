import numpy as np


def add_gaussian_noise(
    image,
    sigma=15,
    seed=None
):
    """Add Gaussian intensity noise to an image."""

    if sigma < 0:
        raise ValueError(
            "Noise sigma cannot be negative"
        )

    rng = np.random.default_rng(seed)

    noise = rng.normal(
        loc=0,
        scale=sigma,
        size=image.shape
    )

    noisy = image.astype(np.float32) + noise

    noisy = np.clip(noisy, 0, 255)

    return noisy.astype(np.uint8)
