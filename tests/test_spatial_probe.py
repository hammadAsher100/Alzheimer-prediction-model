"""Small synthetic checks for spatial probe preprocessing helpers."""

from __future__ import annotations

from unittest import TestCase

import numpy as np

import probe_spatial


def synthetic_scan(dx: int = 0, dy: int = 0, brightness: float = 1.0) -> np.ndarray:
    """A simple filled elliptical outline with an internal dark structure."""
    yy, xx = np.mgrid[: probe_spatial.SIZE, : probe_spatial.SIZE]
    x = xx - (80 + dx)
    y = yy - (76 + dy)
    inside = (x / 38) ** 2 + (y / 31) ** 2 <= 1
    image = np.zeros((probe_spatial.SIZE, probe_spatial.SIZE), dtype=np.float32)
    image[inside] = 100
    internal = ((x + 8) / 9) ** 2 + ((y - 2) / 15) ** 2 <= 1
    image[internal] = 35
    return np.clip(image * brightness, 0, 255).round().astype(np.uint8)


class SpatialProbeTest(TestCase):
    def test_foreground_cleanup_removes_background_and_keeps_internal_intensity(self):
        image = synthetic_scan()
        image[0, 0] = 200
        image[76, 72] = 4
        cleaned, _, _ = probe_spatial.variants(
            image,
            probe_spatial.foreground(image)[1],
            np.zeros((len(probe_spatial.ANGLES), 64, 64), dtype=np.float32),
        )

        self.assertEqual(cleaned[0, 0], 0)
        self.assertGreater(np.count_nonzero(cleaned), 0)
        self.assertEqual(cleaned[76, 72], 4)
        self.assertEqual(cleaned[76, 120], 0)

    def test_variants_corrects_translation_toward_fixed_reference(self):
        reference = synthetic_scan()
        target = probe_spatial.foreground(reference)[1]
        shifted = synthetic_scan(dx=7, dy=-5)
        bank = np.zeros((len(probe_spatial.ANGLES), 64, 64), dtype=np.float32)

        _, _, aligned = probe_spatial.variants(shifted, target, bank)
        mask, aligned_info = probe_spatial.foreground(aligned)
        self.assertTrue(mask.any())
        np.testing.assert_allclose(aligned_info[:2], target[:2], atol=1.5)

    def test_brightness_normalization_uses_fixed_reference_intensity(self):
        reference = synthetic_scan()
        target = probe_spatial.foreground(reference)[1]
        dim = synthetic_scan(brightness=0.8)
        _, normalized, _ = probe_spatial.variants(
            dim,
            target,
            np.zeros((len(probe_spatial.ANGLES), 64, 64), dtype=np.float32),
        )

        self.assertAlmostEqual(
            float(np.percentile(normalized[normalized > 0], 95)), target[3], delta=1.0
        )

    def test_alignment_reduces_rotation_error(self):
        reference = synthetic_scan()
        target, bank = probe_spatial.fit_reference([reference])
        from PIL import Image

        tilted = np.asarray(
            probe_spatial.affine(Image.fromarray(reference), target, target, 8, 1)
        )
        _, _, aligned = probe_spatial.variants(tilted, target, bank)
        self.assertLess(
            np.abs(aligned.astype(float) - reference).mean(),
            np.abs(tilted.astype(float) - reference).mean(),
        )

    def test_blank_image_is_rejected_as_insufficient_foreground(self):
        with self.assertRaisesRegex(ValueError, "Insufficient foreground"):
            probe_spatial.foreground(
                np.zeros((probe_spatial.SIZE, probe_spatial.SIZE), dtype=np.uint8)
            )


if __name__ == "__main__":
    from unittest import main

    main()
