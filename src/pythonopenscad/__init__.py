"""Build solid models in Python, and write STL, 3MF, GLB, PNG and OpenSCAD files.

Guides and examples: https://owebeeone.github.io/pythonopenscad/

A plate with a hole, written for printing and measured::

    from pythonopenscad import Cube, Cylinder, generate_resources

    plate = Cube([40, 20, 4]) - Cylinder(h=6, r=3, _fn=64).translate([20, 10, -1])
    generate_resources(plate, stl="plate.stl", png="plate.png")
    print(plate.measure())

Rules worth knowing:

* Lengths are in millimetres and angles in degrees. Z is up.
* Settings go in the first call and shapes in the second, as in
  ``Color("red")(part)`` and ``Difference()(body, hole)``. For a list of
  shapes, use ``Union()(*shapes)``.
* ``a + b`` joins shapes, ``a - b`` cuts, and ``a * b`` keeps the overlap.
* Methods such as ``translate``, ``rotate`` and ``color`` return a new shape, and
  apply in the order written.
* A cut should pass a little beyond the surface that it opens, like the
  cylinder above. Parts to be fused should overlap.
* ``_fn`` sets the number of segments in a full circle.
* ``generate_resources`` writes every file format. ``measure()`` reports bounds,
  size, volume and separate pieces, which is a quick way to check a model.
* For several materials in one file, give each region a
  ``pythonopenscad.materials.Material`` with ``setDescriptor``, and hold the
  regions in a ``LazyUnion``. Regions should touch, not overlap.
* For exact curves, use ``Linear_Extrude(path=...)`` with an outline from
  ``pythonopenscad.path``.

For complete parts to copy from, see ``help(pythonopenscad.examples.parts)``.

OpenSCAD is needed only to open the ``.scad`` files.
"""
from . import path
from ._extrusion_profile import ExtrusionProfile
from .base import (
    Arg,
    Circle,
    CodeDumper,
    CodeDumperForPython,
    Color,
    ConversionException,
    Cube,
    Cylinder,
    Difference,
    DuplicateNamingOfArgs,
    Fill,
    Hull,
    Import,
    IndentLevelStackEmpty,
    InitializerNotAllowed,
    Intersection,
    InvalidIndentLevel,
    InvalidValue,
    InvalidValueForBool,
    InvalidValueForStr,
    LazyUnion,
    Linear_Extrude,
    Minkowski,
    Mirror,
    Module,
    Multmatrix,
    OSC_FALSE,
    OSC_TRUE,
    Offset,
    OpenScadApiSpecifier,
    OscKeyword,
    ParameterDefinedMoreThanOnce,
    ParameterNotDefined,
    Polygon,
    Polyhedron,
    PoscBase,
    PoscBaseException,
    PoscParentBase,
    POSC_GLOBALS,
    PoscGlobals,
    Projection,
    RequiredParameterNotProvided,
    Render,
    Resize,
    Rotate,
    Rotate_Extrude,
    Scale,
    Sphere,
    Square,
    Surface,
    Text,
    TooManyParameters,
    Translate,
    Union,
    VECTOR2_FLOAT,
    VECTOR2_FLOAT_DEFAULT_1,
    VECTOR3OR4_FLOAT,
    VECTOR3_BOOL,
    VECTOR3_FLOAT,
    VECTOR3_FLOAT_DEFAULT_1,
    VECTOR4_FLOAT,
    apply_posc_attributes,
    bool_strict,
    circle,
    color,
    copy,
    cube,
    cylinder,
    difference,
    hull,   
    intersection,
    lazy_union,
    linear_extrude,
    list_of,
    minkowski,
    mirror,
    module,
    multmatrix,
    of_set,
    offset,
    one_of,
    polygon,
    polyhedron,
    projection,
    render,
    resize,
    rotate,
    rotate_extrude,
    scale,
    sphere,
    square,
    str_strict,
    surface,
    text,
    translate,
    union
)

from pythonopenscad.modifier import (
    OscModifier,
    BACKGROUND,
    DISABLE,
    SHOW_ONLY,
    DEBUG,
    TRANSPARENT,
    BASE_MODIFIERS_SET,
    BASE_MODIFIERS,
    InvalidModifier,
    PoscModifiers,
    PoscRendererBase,
)

from pythonopenscad.m3dapi import (
    M3dRenderer,
    RenderContext,
    RenderContextManifold,
    RenderContextCrossSection,
    Mode
)

# Try to import the viewer module, but don't fail if OpenGL is not available
try:
    from pythonopenscad.viewer.viewer import (
        BoundingBox,
        Model,
        Viewer,
        create_viewer_with_models
    )
    HAS_VIEWER = True
except ImportError:
    HAS_VIEWER = False

from .components import Component, Ontology
from .deviations import Deviation, DeviationReport, MeshCorner, SweepSampling
from .measurement import Measurement
from .resources import generate_resources
from .session import RenderSession

__all__ = [
    "path",
    "generate_resources",
    "Component",
    "Ontology",
    "Deviation",
    "DeviationReport",
    "Measurement",
    "MeshCorner",
    "SweepSampling",
    "RenderSession",
    "Arg",
    "BACKGROUND",
    "BASE_MODIFIERS",
    "BASE_MODIFIERS_SET",
    "Circle",
    "CodeDumper",
    "CodeDumperForPython",
    "Color",
    "ConversionException",
    "Cube",
    "Cylinder",
    "DEBUG",
    "DISABLE",
    "Difference",
    "DuplicateNamingOfArgs",
    "Fill",
    "Hull",
    "Import",
    "IndentLevelStackEmpty",
    "InitializerNotAllowed",
    "Intersection",
    "InvalidIndentLevel",
    "InvalidModifier",
    "InvalidValue",
    "InvalidValueForBool",
    "InvalidValueForStr",
    "LazyUnion",
    "Linear_Extrude",
    "ExtrusionProfile",
    "Minkowski",
    "Mirror",
    "Module",
    "Multmatrix",
    "OSC_FALSE",
    "OSC_TRUE",
    "Offset",
    "OpenScadApiSpecifier",
    "OscKeyword",
    "OscModifier",
    "ParameterDefinedMoreThanOnce",
    "ParameterNotDefined",
    "Polygon",
    "Polyhedron",
    "PoscBase",
    "PoscBaseException",
    "PoscGlobals",
    "POSC_GLOBALS",
    "PoscModifiers",
    "PoscParentBase",
    "PoscRendererBase",
    "Projection",
    "RequiredParameterNotProvided",
    "Render",
    "Resize",
    "Rotate",
    "Rotate_Extrude",
    "SHOW_ONLY",
    "Scale",
    "Sphere",
    "Square",
    "Surface",
    "TRANSPARENT",
    "Text",
    "TooManyParameters",
    "Translate",
    "Union",
    "VECTOR2_FLOAT",
    "VECTOR2_FLOAT_DEFAULT_1",
    "VECTOR3OR4_FLOAT",
    "VECTOR3_BOOL",
    "VECTOR3_FLOAT",
    "VECTOR3_FLOAT_DEFAULT_1",
    "VECTOR4_FLOAT",
    "apply_posc_attributes",
    "bool_strict",
    "circle",
    "color",
    "copy",
    "cube",
    "cylinder",
    "difference",
    "hull",   
    "intersection",
    "lazy_union",
    "linear_extrude",
    "list_of",
    "minkowski",
    "mirror",
    "module",
    "multmatrix",
    "of_set",
    "offset",
    "one_of",
    "polygon",
    "polyhedron",
    "projection",
    "render",
    "resize",
    "rotate",
    "rotate_extrude",
    "scale",
    "sphere",
    "square",
    "str_strict",
    "surface",
    "text",
    "translate",
    "union",
    "M3dRenderer",
    "RenderContext",
    "RenderContextManifold",
    "RenderContextCrossSection",
    "Mode"
]

# Add viewer classes if available
if HAS_VIEWER:
    __all__.extend([
        "BoundingBox",
        "Model",
        "Viewer",
        "create_viewer_with_models"
    ])
