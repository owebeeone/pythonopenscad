"""Screen-space keyboard and mouse help for the GLUT viewer."""

from functools import lru_cache

import OpenGL.GL as gl
from PIL import Image, ImageDraw, ImageFont


def help_columns(*, wheel, msaa, shaders, materials):
    display = [
        ("n / N", "Cycle provided / computed / face normals"),
        ("w", "Toggle wireframe"),
        ("b", "Toggle backface culling"),
        ("z", "Toggle wireframe depth occlusion"),
        ("f", "Toggle wireframe polygon offset"),
        ("x", "Cycle bounding box modes"),
        ("+", "Toggle axes"),
        ("g", "Toggle axis ticks"),
        ("v", "Toggle axis values"),
        ("t", "Toggle dashed negative axes"),
    ]
    if msaa:
        display.append(("a", "Toggle multisampling"))
    if shaders:
        display.append(("h", "Switch shader / legacy rendering"))
    if not materials:
        display.append(("c", "Toggle coalesced models"))

    mouse = [
        ("Left drag", "Rotate"),
        ("Right drag", "Pan"),
        ("Middle drag", "Zoom"),
        ("Left + right drag", "Zoom"),
    ]
    if wheel:
        mouse.append(("Wheel", "Zoom"))

    right = [("Mouse", tuple(mouse))]
    if materials:
        limit = min(9, materials)
        number_keys = f"1-{limit}" if limit > 1 else "1"
        right.append(("Materials", (
            ("[ / ]", "Select previous / next material"),
            ("m / M", "Toggle selected material"),
            (number_keys, "Select and toggle material by number"),
            ("0", "Show all materials"),
        )))
    right.append(("Tools", (
        ("s", "Save a screenshot"),
        ("d", "Print OpenGL diagnostics"),
        ("p", "Print shader diagnostics"),
        ("* / &", "Run fast / slow shortcut demo"),
    )))

    return (
        (("View", (
            ("r", "Reset view"),
            ("o", "Switch perspective / orthographic"),
            ("= / -", "Zoom in / out"),
            ("? / F1", "Show or hide help"),
            ("Esc", "Close viewer"),
        )), ("Display", tuple(display))),
        tuple(right),
    )


def _column_dimensions(column, font, line, gap):
    key_widths = [max(font.getlength(key) for key, _ in rows) for _, rows in column]
    width = max(key_width + gap + font.getlength(label)
                for key_width, (_, rows) in zip(key_widths, column) for _, label in rows)
    height = sum(line * (1 + len(rows)) + gap for _, rows in column) - gap
    return key_widths, round(width + 1), height


@lru_cache(maxsize=8)
def _help_panel(columns, width, height, normal_mode=None):
    # Keep a margin around the black surface and shrink for smaller windows.
    max_width, max_height = max(1, width - 24), max(1, height - 24)
    for size in range(17, 10, -1):
        gap, line = size // 2 + 2, size + 4
        padding = size
        font = ImageFont.load_default(size=size)
        heading = ImageFont.load_default(size=size + 4)
        title = f"Viewer controls - {normal_mode}" if normal_mode else "Viewer controls"
        dismiss = "? / F1 Hide help"
        title_width = heading.getlength(title) + gap * 2 + font.getlength(dismiss)
        best_scale = 0.
        for groups in (columns, (columns[0] + columns[1],)):
            sizes = [_column_dimensions(col, font, line, gap) for col in groups]
            content_width = sum(entry[1] for entry in sizes) + 2 * gap * (len(groups) - 1)
            candidate_width = max(content_width, round(title_width + 1)) + 2 * padding
            candidate_height = max(entry[2] for entry in sizes) + line + 2 * padding + 2 * gap
            scale = min(max_width / candidate_width, max_height / candidate_height)
            if scale > best_scale:
                best_scale = scale
                layout, measurements = groups, sizes
                panel_width, panel_height = candidate_width, candidate_height
            if scale >= 1:
                break
        if best_scale >= 1:
            break

    image = Image.new("RGBA", (panel_width, panel_height), (0, 0, 0, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, panel_width - 1, panel_height - 1), outline="#525252")
    draw.text((padding, padding), title, font=heading, fill="white", anchor="lt")
    draw.text((panel_width - padding, padding + 2), dismiss, font=font,
              fill="#d0dded", anchor="rt")
    divider = padding + line + gap
    draw.line((padding, divider, panel_width - padding, divider), fill="#525252")
    x = padding
    for column, (key_widths, column_width, _) in zip(layout, measurements):
        y = divider + gap
        for (section, rows), key_width in zip(column, key_widths):
            draw.text((x, y), section, font=font, fill="#aacdff", anchor="lt")
            y += line
            for key, label in rows:
                draw.text((x, y), key, font=font, fill="white", anchor="lt")
                draw.text((x + key_width + gap, y), label, font=font, fill="#e2e2e2", anchor="lt")
                y += line
            y += gap
        x += column_width + 2 * gap

    # A very small viewport may need to scale below the usual minimum font size.
    image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
    return image.width, image.height, image.transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes()


def draw_help_overlay(columns, width, height, normal_mode=None):
    """Composite the opaque help panel over the current compatibility framebuffer."""
    if width <= 0 or height <= 0:
        return
    panel_width, panel_height, pixels = _help_panel(columns, width, height, normal_mode)
    program = int(gl.glGetIntegerv(gl.GL_CURRENT_PROGRAM)) if gl.glUseProgram else 0
    gl.glPushAttrib(gl.GL_CURRENT_BIT | gl.GL_ENABLE_BIT | gl.GL_COLOR_BUFFER_BIT | gl.GL_PIXEL_MODE_BIT)
    gl.glPushClientAttrib(gl.GL_CLIENT_PIXEL_STORE_BIT)
    try:
        if program:
            gl.glUseProgram(0)
        for capability in (gl.GL_DEPTH_TEST, gl.GL_STENCIL_TEST, gl.GL_BLEND,
                           gl.GL_ALPHA_TEST, gl.GL_SCISSOR_TEST):
            gl.glDisable(capability)
        gl.glColorMask(True, True, True, True)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glPixelZoom(1, 1)
        gl.glWindowPos2i((width - panel_width) // 2, (height - panel_height) // 2)
        gl.glDrawPixels(panel_width, panel_height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, pixels)
    finally:
        if program:
            gl.glUseProgram(program)
        gl.glPopClientAttrib()
        gl.glPopAttrib()
