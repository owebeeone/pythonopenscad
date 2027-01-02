"""Compare the same volcanic ridge sampled as numeric heights and PNG pixels."""
import sys

import numpy as np
from PIL import Image
from pythonopenscad import Color, LazyUnion, Surface, generate_resources

y, x = np.mgrid[-18:19, -18:19]
radius = np.hypot(x, y)
ridge = np.exp(-((radius - 6) / 4)**2)
heights = 12 * ridge * (1 + .15 * np.sin(x / 2) * np.cos(y / 3))
heights[radius > 16] = 0
np.savetxt("ridge.dat", heights, fmt="%.5f")

# Text starts at low Y, PNG starts at high Y. Map 15 mm to white.
pixels = np.rint(heights[::-1] * 255 / 15).astype(np.uint8)
Image.fromarray(pixels).save("ridge.png")
text = Surface("ridge.dat", center=True)
# PNG maps white to 100 and its base is one unit below the minimum.
image = Surface("ridge.png", center=True).scale([1, 1, .15])
model = LazyUnion()(
    Color("lightseagreen")(text.translate([-20, 0, 0])),
    Color("peru")(image.translate([20, 0, 0])),
)
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, glb="ridges.glb", axes=False,
                       png="heightmap.png" if "--png" in sys.argv else None)
