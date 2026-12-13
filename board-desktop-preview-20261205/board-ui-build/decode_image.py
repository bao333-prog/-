from PIL import Image, ImageOps
import sys
with Image.open(sys.argv[1]) as image:
    if image.width > 16000 or image.height > 16000 or image.width*image.height > 60000000:
        raise ValueError("Image dimensions too large")
    ImageOps.exif_transpose(image).convert("RGBA").save(sys.argv[2])
