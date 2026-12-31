"""Render several related models without building the shapes they share again."""
from pythonopenscad.m3dapi import M3dRenderer, RenderContext, RendererState
from pythonopenscad.modifier import PoscRendererBase
from pythonopenscad.render_cache import RenderCache


class RenderSession:
    """Shares repeated shapes between every render made through it.

    Use one for models that have shapes in common, such as the parts and
    examples of one design::

        with RenderSession() as session:
            session.generate_resources(whole, stl="whole.stl")
            for name, part in parts.items():
                session.generate_resources(part, stl=f"{name}.stl")

    Results are the same as without a session. Shapes, and files that they
    import, may change between renders. Closing the session frees the shared
    shapes. Contexts and meshes that it returned stay valid. Use a session from
    one thread at a time.
    """

    def __init__(self):
        self._cache = RenderCache(keep=True)
        self._closed = False

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._closed = True
        self._cache.clear()

    def _check_open(self):
        if self._closed:
            raise RuntimeError("The render session is closed")

    def render(self, model: PoscRendererBase) -> RenderContext:
        """Render a whole model, like ``model.renderObj(M3dRenderer())``."""
        self._check_open()
        try:
            return self._cache.render(model, M3dRenderer(state=RendererState(cache=self._cache)))
        finally:
            self._cache.end_render()

    def render_regions(self, model, *, printable=True):
        """Yield each material's name and context."""
        from pythonopenscad.materials import render_regions
        return render_regions(model, printable=printable, session=self)

    def export_regions(self, model):
        """Yield each region's material name, whether it is physical, and its solid."""
        from pythonopenscad.materials import export_regions
        return export_regions(model, session=self)

    def measure(self, model):
        """Measure a 2D or 3D model, like ``model.measure()``."""
        self._check_open()
        from pythonopenscad.measurement import measure
        return measure(model, session=self)

    def generate_resources(self, model, **outputs):
        """Write files. See ``pythonopenscad.generate_resources`` for the outputs."""
        from pythonopenscad.resources import generate_resources
        return generate_resources(model, session=self, **outputs)
