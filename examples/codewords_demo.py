
# visualize the data codeword placement of a QR-code symbol of an arbitrary version (size)
# inspired by: https://commons.wikimedia.org/wiki/File:QR_Ver3_Codeword_Ordering.svg

import itertools

import matplotlib.pyplot as plt
import numpy as np

from qr_code.geom import QRGeom
from qr_code.mapping import ModuleMapping
from qr_code.util import QRVersion

version: QRVersion = QRVersion(21)
geom = QRGeom(version)
mapping = ModuleMapping(geom)

m = np.zeros((version.modules, ) * 2, dtype=int)
color_cycler = itertools.cycle(range(1, 20))  # 0 is reserved for function pattern modules, requires discrete/qualitative color map of size 20
for symbol in mapping:
    c = next(color_cycler)  # cycle through colors
    # plot all bits of a single symbol in same color
    for bx, by in symbol:
        m[by, bx] = c

fig, ax = plt.subplots()
ax.imshow(m, cmap="tab20")
plt.savefig("codewords.png")
