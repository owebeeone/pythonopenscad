"""Render a resolved boundary without confusing SVG pieces with authoring IDs."""
from html import escape

from pythonopenscad.path import EllipticalArc, Line


def point(z):
    return f"{z.real:.9g},{-z.imag:.9g}"


def cubic_commands(piece, a, b, tolerance, depth=0):
    """Interpolate thirds, check intermediate positions and bisect if needed."""
    def at(u):
        return piece.frame(a + (b-a)*u).position

    p, q = piece.frame(a).position, piece.frame(b).position
    x = 27*at(1/3) - 8*p - q
    y = 27*at(2/3) - p - 8*q
    c, d = (2*x-y)/18, (2*y-x)/18

    def error(t):
        s = 1-t
        return abs(at(t) - (p*s**3 + 3*c*s*s*t + 3*d*s*t*t + q*t**3))

    if max(error(i/8) for i in range(1, 8)) <= tolerance:
        return [f"C{point(c)} {point(d)} {point(q)}"]
    if depth >= 12:
        raise ValueError("SVG fit did not converge")
    m = (a+b)/2
    return (cubic_commands(piece, a, m, tolerance, depth+1)
            + cubic_commands(piece, m, b, tolerance, depth+1))


def commands(piece, curve, tolerance):
    a, b = piece.traversal_range
    start = piece.frame(a).position
    result = ["M" + point(start)]
    if isinstance(curve, Line):
        return result + ["L" + point(piece.frame(b).position)]
    # Only use SVG circular arcs for verified circle axes or round joins.
    circle = (isinstance(curve, EllipticalArc)
              and abs(curve.x_axis) == abs(curve.y_axis)
              and (curve.x_axis.conjugate()*curve.y_axis).real == 0)
    samples = piece.sample(tolerance=.02)
    for first, last in zip(samples, samples[1:]):
        p, q = first.frame.position, last.frame.position
        if circle or piece.join_id is not None:
            n, m = first.frame.normal, last.frame.normal
            radius = abs(q-p)/abs(m-n)
            sweep = int((n.conjugate()*m).imag < 0)
            result.append(f"A{radius:.9g},{radius:.9g} 0 0 {sweep} {point(q)}")
        else:
            result.extend(cubic_commands(piece, first.address.t, last.address.t, tolerance))
    return result


def diagram(boundary, links, *, bounds=None):
    """One focus target per source, even across rings and disconnected intervals."""
    curves = {s.id: s.spans[0].curve if len(s.spans) == 1 else None
              for contour in boundary.path.contours for s in contour.segments}
    groups = {}
    for ring in boundary.rings:
        for piece in ring:
            if piece.join_id is None:
                ids = (piece.source_id,)
            else:
                ids = (piece.join_id.incoming.segment_id, piece.join_id.outgoing.segment_id)
            data = commands(piece, curves.get(piece.source_id), .0001)
            lo, hi = piece.t_range
            groups.setdefault(ids, []).append(
                f'<path data-range="{lo:.8g} {hi:.8g}" d="{" ".join(data)}"/>')
    (xmin, ymin), (xmax, ymax) = bounds or boundary.bounds()
    pad = max(xmax-xmin, ymax-ymin)*.1
    view = f"{xmin-pad} {-ymax-pad} {xmax-xmin+2*pad} {ymax-ymin+2*pad}"
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}" '
           'aria-label="Section outline. Select a curve to see its definition." '
           'fill="none" stroke="#087f83" stroke-width=".075" stroke-linecap="round">']
    for ids, paths in groups.items():
        label = escape(" + ".join(ids))
        href = escape(links[ids[0] if len(ids)==1 else None], quote=True)
        svg.append(f'<a href="{href}" data-edges="{label}" aria-label="{label}">'
                   f'<title>{label}</title>{"".join(paths)}</a>')
    return "".join(svg) + "</svg>"
