import base64
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from scripts.build_review import image_data


class ReviewImageTests(unittest.TestCase):
    def test_review_embeds_privacy_masked_copy_without_mutating_source(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "source.png"
            source = Image.new("RGB", (1280, 720), (20, 90, 210))
            source.save(path)
            before = path.read_bytes()

            embedded = image_data(path)
            decoded = base64.b64decode(embedded.split(",", 1)[1])
            with Image.open(BytesIO(decoded)) as result:
                self.assertLessEqual(max(abs(a-b) for a,b in zip(result.getpixel((10, 715)), (26,27,29))), 5)
                self.assertLessEqual(max(abs(a-b) for a,b in zip(result.getpixel((1270, 715)), (26,27,29))), 5)
                self.assertGreater(result.getpixel((640, 360))[2], 150)
            self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
