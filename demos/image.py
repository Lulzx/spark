"""Apply a point transform to a Pillow test image, then save the result."""
from pathlib import Path

import numpy as np
from PIL import Image

from .runtime import execute


def contrast(pixel):
    return (((pixel - 128) * 2) + 140).clip(0, 255),


def run(compiler, cp):
    source = Image.linear_gradient("L").resize((513, 257))
    expected = source.point(lambda x: max(0, min(255, 2 * x - 116)))
    pixels, = execute(compiler, "Pillow contrast", contrast, [source], [expected], cp)
    result = Image.fromarray(pixels.astype(np.uint8).reshape(source.height, source.width))
    preview = Image.new("L", (source.width * 2, source.height))
    preview.paste(source)
    preview.paste(result, (source.width, 0))
    path = Path("build") / "contrast.png"
    preview.save(path)
    print(f"  Before and after: {path}")
