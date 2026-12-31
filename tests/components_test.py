import json
import struct

import manifold3d as m3d
import numpy as np
import pytest
import pythonopenscad as p
from anchorscad_lib.threemf import read_annotations, read_model
from pythonopenscad.glb import write_glb, write_glb_regions
from pythonopenscad.materials import Material, export_regions
from pythonopenscad.render_cache import share
from pythonopenscad.threemf import write_3mf

C1 = p.Component('power/C1', 'C1', {'value': '100nF', 'pins': [1, 2]})
C2 = p.Component('power/C2')
ONTOLOGY = p.Ontology(
    (('power/C1', 'ceramic'), ('power/C1', 'decoupling'),
     ('ceramic', 'capacitor'), ('decoupling', 'capacitor')),
    {'capacitor': {'symbol': 'C', 'naïve': None}})
ONTOLOGY_JSON = {'edges': [list(e) for e in ONTOLOGY.edges], 'nodes': dict(ONTOLOGY.nodes)}


def board():
    """Two components of the same materials, and one unlabelled shape."""
    def region(x, material, component=None, colour=None):
        cube = p.Cube([1, 2, 3])
        if colour:
            cube = p.Color(c=colour)(cube)
        return cube.translate([x, 0, 0]).setDescriptor(Material(material, component=component))

    return p.LazyUnion()(
        region(0, 'body', C1, [1, 0, 0]), region(2, 'metal', C1, [0, 0, 1, .5]), region(4, 'body', C2, [1, 0, 0]),
        region(6, 'metal', C2, [0, 0, 1, .5]), region(8, 'board', None, [0, .5, 0]),
        region(10, 'guide').setDescriptor(Material('guide', False))
    ).setMetadataName('Board').setDescriptor(ONTOLOGY)


def read_glb(path):
    data = path.read_bytes()
    assert struct.unpack_from('<4sII', data) == (b'glTF', 2, len(data))
    length, kind = struct.unpack_from('<I4s', data, 12)
    assert kind == b'JSON' and length % 4 == 0
    document = json.loads(data[20:20 + length])
    size, kind = struct.unpack_from('<I4s', data, 20 + length)
    assert kind == b'BIN\0' and size % 4 == 0 and document['buffers'] == [{'byteLength': size}]
    body = data[28 + length:]
    assert len(body) == size

    def array(index):
        accessor = document['accessors'][index]
        view = document['bufferViews'][accessor['bufferView']]
        width = {'SCALAR': 1, 'VEC3': 3, 'VEC4': 4}[accessor['type']]
        dtype = {5126: '<f4', 5125: '<u4'}[accessor['componentType']]
        assert view['byteOffset'] % 4 == 0 and view['byteLength'] == 4 * width * accessor['count']
        values = np.frombuffer(body, dtype, width * accessor['count'], view['byteOffset'])
        return values.reshape(-1, width) if width > 1 else values

    return document, array


def test_3mf_groups_materials_by_component(tmp_path):
    path = tmp_path / 'board.3mf'
    write_3mf(board(), path)
    model = read_model(path)
    assert read_annotations(model) == {
        'components': {'power/C1': {'label': 'C1', 'data': {'value': '100nF', 'pins': [1, 2]}}, 'power/C2': {}},
        'ontology': ONTOLOGY_JSON}
    objects = {o.id: o for o in model.resources.objects}
    top = [objects[c.objectid] for c in objects[model.build.item.objectid].components.entries]
    assert [(o.name, o.component, [objects[c.objectid].name for c in o.components.entries] if o.components else None)
            for o in top] == [('C1', 'power/C1', ['body', 'metal']), ('power/C2', 'power/C2', ['body', 'metal']),
                              ('board', None, None)]
    # An object must come before any that refer to it.
    seen = set()
    for obj in model.resources.objects:
        assert all(c.objectid in seen for c in (obj.components.entries if obj.components else ()))
        seen.add(obj.id)


def test_models_without_components_have_no_extension(tmp_path):
    from zipfile import ZipFile
    write_3mf(p.Cube(1), tmp_path / 'plain.3mf')
    text = ZipFile(tmp_path / 'plain.3mf').read('3D/3dmodel.model')
    assert b'anchorscad' not in text
    assert read_annotations(read_model(tmp_path / 'plain.3mf')) is None
    write_glb(p.Cube(1), tmp_path / 'plain.glb')
    assert 'extras' not in read_glb(tmp_path / 'plain.glb')[0]['scenes'][0]


def test_glb_structure(tmp_path):
    path = tmp_path / 'board.glb'
    assert p.generate_resources(board(), glb=path) == {'glb': path}
    document, array = read_glb(path)
    nodes = document['nodes']
    assert document['scenes'][0]['extras']['anchorscad']['ontology'] == ONTOLOGY_JSON
    root = nodes[document['scenes'][0]['nodes'][0]]
    top = [nodes[i] for i in root['children']]
    assert [n['name'] for n in top] == ['C1', 'power/C2', 'board', 'guide']
    assert top[0]['extras'] == {'component': 'power/C1', 'label': 'C1', 'data': {'value': '100nF', 'pins': [1, 2]}}
    assert top[1]['extras'] == {'component': 'power/C2'}
    assert top[3]['extras'] == {'printable': False}
    assert [nodes[i]['name'] for i in top[0]['children']] == ['body', 'metal']
    materials = {m['name']: m for m in document['materials']}
    assert len(materials) == len(document['materials']) == 4
    assert materials['body']['pbrMetallicRoughness']['baseColorFactor'] == [1, 0, 0, 1]
    assert materials['board']['pbrMetallicRoughness']['baseColorFactor'][1] == pytest.approx(.214, abs=.001)
    assert materials['metal']['alphaMode'] == 'BLEND' and 'alphaMode' not in materials['body']

    # The geometry is closed, faces outwards, and sits where the model does.
    # A shading crease can use several attribute vertices at one position.
    mesh = document['meshes'][nodes[top[0]['children'][1]]['mesh']]['primitives'][0]
    points, faces = array(mesh['attributes']['POSITION']), array(mesh['indices']).reshape(-1, 3)
    welded, indices = np.unique(points, axis=0, return_inverse=True)
    solid = m3d.Manifold(m3d.Mesh(welded, indices[faces].astype(np.uint32)))
    assert solid.volume() == pytest.approx(6)
    bounds = document['accessors'][mesh['attributes']['POSITION']]
    assert bounds['min'] == [2, 0, 0] and bounds['max'] == [3, 2, 3]
    # glTF is in metres and Y is up.
    matrix = np.reshape(root['matrix'], (4, 4)).T
    np.testing.assert_allclose(matrix @ [1000, 2000, 3000, 1], [1, 3, -2, 1])
    assert np.linalg.det(matrix[:3, :3]) > 0


def test_glb_keeps_varying_colours(tmp_path):
    write_glb(p.Union()(p.Color(c=[1, 0, 0])(p.Cube(1)), p.Color(c=[0, 0, 1])(p.Cube(1).translate([3, 0, 0]))),
              tmp_path / 'two.glb')
    document, array = read_glb(tmp_path / 'two.glb')
    attributes = document['meshes'][0]['primitives'][0]['attributes']
    points, colours = array(attributes['POSITION']), array(attributes['COLOR_0'])
    np.testing.assert_allclose(colours[points[:, 0] <= 1], [[1, 0, 0, 1]] * (points[:, 0] <= 1).sum(), atol=1e-6)
    np.testing.assert_allclose(colours[points[:, 0] >= 3], [[0, 0, 1, 1]] * (points[:, 0] >= 3).sum(), atol=1e-6)


def _glb_mesh(solid, path):
    write_glb_regions([("profile", True, solid)], path)
    document, array = read_glb(path)
    primitive, = document["meshes"][0]["primitives"]
    attributes = {key: array(index) for key, index in primitive["attributes"].items()}
    faces = array(primitive["indices"]).reshape(-1, 3)
    assert np.max(faces) < len(attributes["POSITION"])
    if "NORMAL" in attributes:
        accessor = document["accessors"][primitive["attributes"]["NORMAL"]]
        assert accessor["componentType"] == 5126 and accessor["type"] == "VEC3"
        assert attributes["NORMAL"].shape == attributes["POSITION"].shape
        np.testing.assert_allclose(np.linalg.norm(attributes["NORMAL"], axis=1), 1, atol=1e-6)
    return document, attributes, faces


@pytest.mark.parametrize("varying", [False, True])
def test_glb_preserves_provided_normals_at_a_shallow_profile_join(tmp_path, varying):
    # Two arcs with a 30-degree tangent change. Join properties remain
    # distinct even though the contour forms a single closed solid.
    angle = np.radians(np.linspace(-75., 75., 19))
    offset, edge_y = np.cos(angle[0]), np.sin(angle[0])
    one_side = np.column_stack((np.cos(angle) - offset, np.sin(angle)))
    one_side[[0, -1], 0] = 0
    outline = np.vstack((one_side[:-1], -one_side[:-1]))
    solid = m3d.CrossSection([outline]).extrude(2).calculate_normals(16)

    def properties(point, original):
        x, y, z = point
        normal = original[:3]
        if abs(normal[2]) < .5:
            right_side = x > 0 if x else normal[0] > 0
            radial_x = x + offset if right_side else x - offset
            normal = np.array([radial_x, y, 0])
        colour = [float(z == 0), 0, float(z != 0), .5] if varying else [0, .5, 1, .5]
        return [*(3 * normal), *colour]

    authored = solid.set_properties(7, properties)
    source = authored.to_mesh64()
    assert len(source.merge_from_vert) > 0
    document, attributes, faces = _glb_mesh(authored, tmp_path / "provided.glb")
    expected_points = source.vert_properties[source.tri_verts, :3]
    expected_normals = source.vert_properties[source.tri_verts, 3:6]
    expected_normals = expected_normals / np.linalg.norm(expected_normals, axis=2, keepdims=True)
    np.testing.assert_allclose(attributes["POSITION"][faces], expected_points, atol=1e-6)
    np.testing.assert_allclose(attributes["NORMAL"][faces], expected_normals, atol=1e-6)
    seam = np.all(np.isclose(attributes["POSITION"], [0, edge_y, 2]), axis=1)
    side = attributes["NORMAL"][:, 2] == 0
    split = attributes["NORMAL"][seam & side]
    assert len(split) == 2
    assert np.dot(*split) == pytest.approx(np.cos(np.radians(30)), abs=1e-6)

    material, = document["materials"]
    assert material["alphaMode"] == "BLEND"
    colour = material["pbrMetallicRoughness"]["baseColorFactor"]
    if varying:
        assert colour == [1, 1, 1, 1]
        np.testing.assert_allclose(attributes["COLOR_0"][faces], source.vert_properties[source.tri_verts, 6:10])
    else:
        assert "COLOR_0" not in attributes
        assert colour == [0, .214041, 1, .5]


def test_glb_uses_world_frame_normals_after_mirrored_nonuniform_transform(tmp_path):
    original = np.array([1., 2., 3.])
    recorded = m3d.Manifold.cube().calculate_normals().set_properties(3, lambda *_: original)
    solid = recorded.scale((2, 3, 4)).mirror((1, 0, 0)).translate((5, 6, 7))
    document, attributes, _ = _glb_mesh(solid, tmp_path / "transformed.glb")
    expected = original / [-2, 3, 4]
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(attributes["NORMAL"], np.tile(expected, (len(attributes["NORMAL"]), 1)))
    root = document["nodes"][document["scenes"][0]["nodes"][0]]
    matrix = np.array(root["matrix"]).reshape(4, 4).T[:3, :3]
    displayed = attributes["NORMAL"][0] @ np.linalg.inv(matrix)
    np.testing.assert_allclose(displayed / np.linalg.norm(displayed), expected[[0, 2, 1]] * [1, 1, -1])
    np.testing.assert_allclose(attributes["POSITION"].min(axis=0), [3, 6, 7])


@pytest.mark.parametrize("bad", [0., np.nan, np.inf])
def test_glb_resolves_missing_normals_per_corner_in_a_mixed_mesh(tmp_path, bad):
    def normals(point, _):
        return [.2, .3, 1.] if point[2] else [bad, 0, 0]

    supplied = m3d.Manifold.cube().calculate_normals().set_properties(3, normals)
    other = m3d.Manifold.cube().set_properties(3, lambda *_: [1, 1, 1]).translate((3, 0, 0))
    solid = supplied + other
    assert {int(flag) & 2 for flag in solid.to_mesh64().run_flags} == {0, 2}
    _, attributes, faces = _glb_mesh(solid, tmp_path / "mixed.glb")
    points = attributes["POSITION"][faces]
    actual = attributes["NORMAL"][faces]
    provided = (points[:, :, 0] < 2) & (points[:, :, 2] == 1)
    desired = np.array([.2, .3, 1.])
    desired /= np.linalg.norm(desired)
    np.testing.assert_allclose(actual[provided], np.tile(desired, (provided.sum(), 1)), atol=1e-6)
    face_normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    face_normals /= np.linalg.norm(face_normals, axis=1, keepdims=True)
    np.testing.assert_allclose(actual[~provided], np.repeat(face_normals[:, None, :], 3, axis=1)[~provided])


def test_glb_omits_unrecorded_or_all_invalid_normals(tmp_path):
    raw = m3d.Manifold.cube()
    unrelated = raw.set_properties(3, lambda *_: [1, 2, 3])
    invalid = raw.calculate_normals().set_properties(3, lambda *_: [0, 0, 0])
    for solid in (raw, unrelated, invalid):
        _, attributes, faces = _glb_mesh(solid, tmp_path / "no-normals.glb")
        assert set(attributes) == {"POSITION"}
        assert len(attributes["POSITION"]) == 8
        assert len(faces) == 12


def test_nothing_to_view(tmp_path):
    path = tmp_path / 'empty.glb'
    assert p.generate_resources(p.LazyUnion()(), glb=path) == {} and not path.exists()
    with pytest.raises(ValueError):
        write_glb(p.LazyUnion()(), path)


def test_regions_still_unpack_as_three_values():
    regions = list(export_regions(board()))
    assert [(name, printable) for name, printable, _ in regions][-1] == ('guide', False)
    assert [r.component for r in regions] == [C1, C1, C2, C2, None, None]


def test_one_region_cannot_mix_components():
    mixed = p.LazyUnion()(p.Union()(*[p.Cube(1).setDescriptor(Material('a', component=c)) for c in (C1, C2)]))
    with pytest.raises(ValueError, match='components'):
        list(export_regions(mixed))


def test_one_id_has_one_description(tmp_path):
    model = p.LazyUnion()(*[p.Cube(1).setDescriptor(Material('a', component=c))
                            for c in (C1, p.Component('power/C1', 'other'))])
    for write in (write_3mf, write_glb):
        with pytest.raises(ValueError, match='power/C1'):
            write(model, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('make, message', [
    (lambda: p.Component(''), 'name'),
    (lambda: p.Component('a', data={'x': object()}), 'component a'),
    (lambda: p.Component('a', data={'x': float('nan')}), 'component a'),
    (lambda: p.Ontology((('a', 'b'), ('b', 'c'), ('c', 'a'))), 'loop'),
    (lambda: p.Ontology((('a', 'a'),)), 'loop'),
    (lambda: p.Ontology(('ab',)), 'broader'),
    (lambda: p.Ontology((('a', 'b', 'c'),)), 'broader'),
])
def test_invalid_descriptions(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_descriptions_are_copied():
    data = {'pins': [1]}
    component = p.Component('a', data=data)
    data['pins'].append(2)
    assert component.data == {'pins': [1]}
    assert p.Ontology([('a', 'b'), ('a', 'b')]).edges == (('a', 'b'),)


def test_shared_cutter_is_built_once(monkeypatch):
    built = []
    original = p.Union.renderObj
    monkeypatch.setattr(p.Union, 'renderObj', lambda self, r: built.append(self) or original(self, r))

    def cut(cutter):
        return p.LazyUnion()(*[p.Difference()(p.Cube(3).translate([4 * i, 0, 0]), cutter) for i in range(5)])

    def cutter():
        return p.Union()(p.Cube([30, 1, 1]), p.Cube([30, 1, 1]).translate([0, 2, 2]))

    def volume(model):
        return sum(solid.volume() for _, _, solid in export_regions(model))

    expected = volume(cut(cutter()))
    assert len(built) == 5
    built.clear()
    assert volume(cut(share(cutter()))) == expected
    assert len(built) == 1


def test_share_a_2d_shape():
    def solid(cutter):
        return p.Linear_Extrude(height=2)(p.Difference()(p.Square(4), cutter))

    def volume(model):
        return sum(solid.volume() for _, _, solid in export_regions(model))

    def cutter():
        return p.Union()(p.Circle(1), p.Circle(.5))

    assert volume(solid(share(cutter()))) == volume(solid(cutter())) < 32


@pytest.mark.parametrize("varying", [False, True])
@pytest.mark.parametrize("alpha", [np.nextafter(1., 0.), .75])
def test_glb_blending_matches_stored_alpha(tmp_path, varying, alpha):
    # Interpolating opaque colours can leave alpha one double-precision
    # step below one, even though it is exactly one in the GLB.
    solid = m3d.Manifold.cube().set_properties(
        7, lambda point, _: [0, 0, 0, point[0] if varying else 1, 0, 0, alpha])
    document, attributes, faces = _glb_mesh(solid, tmp_path / "opacity.glb")
    material, = document["materials"]
    stored = material["pbrMetallicRoughness"]["baseColorFactor"][3]
    if varying:
        stored *= attributes["COLOR_0"][faces, 3].min()
    assert stored == np.float32(alpha)
    assert material.get("alphaMode", "OPAQUE") == ("BLEND" if stored < 1 else "OPAQUE")


def test_part_is_independent_of_material_and_component(tmp_path):
    path = tmp_path / "assembly.glb"
    model = p.LazyUnion()(*[
        p.Cube(1).setDescriptor(Material("default", part=name, component=C1))
        for name in ("left", "right")])
    write_glb(model, path)
    data = path.read_bytes()
    nodes = json.loads(data[20:20 + struct.unpack_from("<I", data, 12)[0]])["nodes"]
    assert [n["extras"]["part"] for n in nodes if "mesh" in n] == ["left", "right"]
    assert any(n.get("extras", {}).get("component") == C1.id for n in nodes)


def test_part_names_in_3mf(tmp_path):
    def piece(x, material, part, physical=True):
        return p.Cube(1).translate([x, 0, 0]).setDescriptor(Material(material, physical, part=part))

    model = p.LazyUnion()(piece(0, 'shell', 'base'), piece(2, 'seal', 'base'), piece(4, 'shell', 'lid'),
                          piece(6, 'shell', None), piece(8, 'guide', 'lid', False))
    write_3mf(model, tmp_path / 'a.3mf')
    objects = [o for o in read_model(tmp_path / 'a.3mf').resources.objects if o.mesh]
    assert [(o.name, o.part) for o in objects] == [
        ('shell', 'base'), ('seal', 'base'), ('shell', 'lid'), ('shell', None), ('guide', 'lid')]
