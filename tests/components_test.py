import json
import struct

import manifold3d as m3d
import numpy as np
import pytest
import pythonopenscad as p
from anchorscad_lib.threemf import read_annotations, read_model
from pythonopenscad.glb import write_glb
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

    # The mesh is closed, faces outwards, and sits where the model does.
    mesh = document['meshes'][nodes[top[0]['children'][1]]['mesh']]['primitives'][0]
    points, faces = array(mesh['attributes']['POSITION']), array(mesh['indices']).reshape(-1, 3)
    solid = m3d.Manifold(m3d.Mesh(points.astype(np.float32), faces.astype(np.uint32)))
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
