# SPDX-License-Identifier: LGPL-2.1-or-later
"""Convert planar SVG or DXF geometry into contours for extrusion.

Canonical source: https://github.com/owebeeone/pythonopenscad-path
The Python OpenSCAD distribution includes the license in pythonopenscad/LICENSE.
"""

from ._dxf import dxf_to_contours
from ._svg import svg_to_contours

__all__ = ["dxf_to_contours", "svg_to_contours"]
