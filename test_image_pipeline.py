"""Model-free tests for NEXORA's original/preview/processing image separation."""
import io
import unittest

from PIL import Image

import config
from image_pipeline import (
    create_preview_image,
    create_processing_image,
    load_original_image,
)


class ImagePipelinePreparationTests(unittest.TestCase):
    def test_original_dimensions_are_preserved(self):
        source = Image.new("RGB", (2400, 1600), (30, 80, 120))
        stream = io.BytesIO()
        source.save(stream, format="PNG")
        stream.seek(0)

        original = load_original_image(stream)

        self.assertEqual(original.size, (2400, 1600))
        self.assertEqual(original.getpixel((0, 0)), (30, 80, 120))

    def test_preview_is_bounded_and_keeps_aspect_ratio(self):
        original = Image.new("RGB", (2400, 1600), (10, 20, 30))
        preview = create_preview_image(original)

        self.assertLessEqual(max(preview.size), config.PREVIEW_MAX_SIDE)
        self.assertAlmostEqual(preview.width / preview.height, 1.5, places=2)
        self.assertEqual(original.size, (2400, 1600))

    def test_processing_copy_uses_existing_safe_limit(self):
        original = Image.new("RGB", (2400, 1600), (40, 50, 60))
        processing = create_processing_image(original)

        self.assertLessEqual(max(processing.size), config.PROCESSING_MAX_SIDE)
        self.assertAlmostEqual(processing.width / processing.height, 1.5, places=2)
        self.assertEqual(original.size, (2400, 1600))

    def test_preview_and_processing_are_independent_copies(self):
        original = Image.new("RGB", (2400, 1600), (70, 80, 90))
        preview = create_preview_image(original)
        processing = create_processing_image(original)

        preview.putpixel((0, 0), (255, 0, 0))
        processing.putpixel((0, 0), (0, 255, 0))

        self.assertEqual(original.getpixel((0, 0)), (70, 80, 90))

    def test_exif_orientation_is_applied_to_original(self):
        source = Image.new("RGB", (80, 40), (100, 110, 120))
        exif = Image.Exif()
        exif[274] = 6
        stream = io.BytesIO()
        source.save(stream, format="JPEG", exif=exif)
        stream.seek(0)

        original = load_original_image(stream)

        self.assertEqual(original.size, (40, 80))


if __name__ == "__main__":
    unittest.main()
