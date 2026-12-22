"""Windowless OpenGL rendering into a Windows memory bitmap."""
from contextlib import contextmanager
from ctypes import (WinDLL, byref, c_void_p, c_int, c_uint, sizeof, create_string_buffer,
                    WinError, get_last_error)
from struct import pack

from OpenGL import WGL as wgl, contextdata

_gdi = WinDLL("gdi32", use_last_error=True)


def _function(name, result, *args):
    fn = getattr(_gdi, name)
    fn.argtypes = args
    fn.restype = result
    return fn


_create_dc = _function("CreateCompatibleDC", c_void_p, c_void_p)
_create_bitmap = _function("CreateDIBSection", c_void_p, c_void_p, c_void_p, c_uint,
                           c_void_p, c_void_p, c_uint)
_select = _function("SelectObject", c_void_p, c_void_p, c_void_p)
_delete = _function("DeleteObject", c_int, c_void_p)
_delete_dc = _function("DeleteDC", c_int, c_void_p)


@contextmanager
def bitmap_context(width, height):
    """Bind a private GDI bitmap, restoring any caller's GL context on exit."""
    previous_dc = wgl.wglGetCurrentDC()
    previous_context = wgl.wglGetCurrentContext()
    dc = _create_dc(None)
    if not dc:
        raise WinError(get_last_error())
    bitmap = original = context = context_id = None
    try:
        # BITMAPINFOHEADER, bottom-up 32-bit RGB.
        header = create_string_buffer(pack("<IiiHHIIiiII", 40, width, height, 1, 32,
                                           0, 0, 0, 0, 0, 0))
        pixels = c_void_p()
        bitmap = _create_bitmap(dc, header, 0, byref(pixels), None, 0)
        if not bitmap:
            raise WinError(get_last_error())
        original = _select(dc, bitmap)
        if not original:
            raise WinError(get_last_error())
        fmt = wgl.PIXELFORMATDESCRIPTOR()
        fmt.nSize = sizeof(fmt)
        fmt.nVersion = 1
        fmt.dwFlags = 0x08 | 0x20  # PFD_DRAW_TO_BITMAP | PFD_SUPPORT_OPENGL
        fmt.cColorBits = 32
        fmt.cDepthBits = 24
        index = wgl.ChoosePixelFormat(dc, byref(fmt))
        if not index or not wgl.SetPixelFormat(dc, index, byref(fmt)):
            raise RuntimeError("No OpenGL bitmap format available")
        context = wgl.wglCreateContext(dc)
        if not context or not wgl.wglMakeCurrent(dc, context):
            raise RuntimeError("Cannot activate OpenGL bitmap context")
        context_id = contextdata.getContext()
        yield
    finally:
        if context:
            wgl.wglMakeCurrent(previous_dc, previous_context)
            wgl.wglDeleteContext(context)
            if context_id is not None:
                contextdata.cleanupContext(context_id)
        if original:
            _select(dc, original)
        if bitmap:
            _delete(bitmap)
        _delete_dc(dc)


def write_png(regions, path, width, height, axes):
    """Render with Windows' bitmap OpenGL implementation and the viewer's axes."""
    from types import SimpleNamespace

    import numpy as np
    from OpenGL import GL as gl, GLU as glu
    from PIL import Image

    from .axes import AxesRenderer

    meshes = [solid.to_mesh() for _, _, solid in regions]
    if meshes:
        lo = np.min([mesh.vert_properties[:, :3].min(axis=0) for mesh in meshes], axis=0)
        hi = np.max([mesh.vert_properties[:, :3].max(axis=0) for mesh in meshes], axis=0)
    else:
        lo, hi = np.full(3, -0.5), np.full(3, 0.5)
    center = (lo + hi) / 2
    span = max(float(np.linalg.norm(hi - lo)), 1e-6)
    aspect = width / height
    distance = 1.5 * span / min(1, aspect)
    eye = center + np.array([1, -1, 1]) * (distance / np.sqrt(3))

    with bitmap_context(width, height):
        gl.glViewport(0, 0, width, height)
        gl.glClearColor(0.98, 0.98, 0.85, 1)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        gl.glMatrixMode(gl.GL_PROJECTION)
        glu.gluPerspective(45, aspect, distance - span, distance + span)
        gl.glMatrixMode(gl.GL_MODELVIEW)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_LIGHTING)
        gl.glEnable(gl.GL_LIGHT0)
        gl.glEnable(gl.GL_COLOR_MATERIAL)
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_POSITION, [0.4, 0.6, 1, 0])
        gl.glLightModelfv(gl.GL_LIGHT_MODEL_AMBIENT, [0.42, 0.42, 0.42, 1])
        glu.gluLookAt(*eye, *center, 0, 0, 1)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glEnableClientState(gl.GL_VERTEX_ARRAY)
        gl.glEnableClientState(gl.GL_NORMAL_ARRAY)
        gl.glEnableClientState(gl.GL_COLOR_ARRAY)
        for mesh in sorted(meshes, key=lambda m: np.any(m.vert_properties[:, 9] < 1)):
            data = mesh.vert_properties
            gl.glVertexPointerf(np.ascontiguousarray(data[:, :3]))
            gl.glNormalPointerf(np.ascontiguousarray(data[:, 3:6]))
            gl.glColorPointerf(np.ascontiguousarray(data[:, 6:10]))
            gl.glDrawElementsui(gl.GL_TRIANGLES, mesh.tri_verts.ravel())
        gl.glDisable(gl.GL_LIGHTING)
        if axes:
            overlay = AxesRenderer(grad_size_px_min=6, font_size_px=18, grad_tick_size_px=(7, 12, 17))
            overlay.draw(SimpleNamespace(get_current_window_dims=lambda: (width, height)))
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
        rgb = gl.glReadPixels(0, 0, width, height, gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
        Image.frombytes("RGB", (width, height), rgb, "raw", "RGB", 0, -1).save(path, "PNG")
