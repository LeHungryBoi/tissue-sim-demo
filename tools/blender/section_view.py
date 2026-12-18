"""CAD-style planar section of the reference and generated skin meshes in the live Blender GUI.

Params: .playwright-cli/blender/section_view.json
  {
    "plane": {"axis": "x", "coord": 0.0, "keep": "positive"},   // keep +side (or "negative")
    "fill": true,                                               // cap the cut with a filled face
    "body_color": [0.78, 0.62, 0.55], "cap_color": [0.92, 0.36, 0.22],
    "items": [
      {"source": "object", "name": "Character - 15% Fat 100% Muscle", "out": "SEC ref 15/100", "x": 1.0},
      {"source": "file", "file": ".playwright-cli/skin-topology/lab/meshes/f100_m100_fix3_current.json", "out": "SEC fit 1/1", "x": 2.0}
    ]
  }
Each item is evaluated to a world-space mesh (modifiers / shape keys applied for Blender
objects), recentred on x = 0 (symmetric body midline), shifted by (x, y, z), cut by the plane,
capped with a second material and placed in the SECTION collection. `focus_view.py` with
`"matcolor": true` then renders body vs cap colours.
"""
import bpy, bmesh, json, os
from mathutils import Matrix, Vector

ROOT = r'D:/Project/tissue-sim-demo'
PARAMS = os.path.join(ROOT, '.playwright-cli/blender/section_view.json')
p = json.load(open(PARAMS, encoding='utf8'))

coll = bpy.data.collections.get('SECTION') or bpy.data.collections.new('SECTION')
if coll.name not in bpy.context.scene.collection.children:
    bpy.context.scene.collection.children.link(coll)


def make_mat(name, color):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.diffuse_color = (color[0], color[1], color[2], 1.0)
    return mat


body_mat = make_mat('SecBodyMat', p.get('body_color', [0.78, 0.62, 0.55]))
cap_mat = make_mat('SecCapMat', p.get('cap_color', [0.92, 0.36, 0.22]))

# Remove previous section objects.
for ob in list(bpy.data.objects):
    if ob.name.startswith('SEC '):
        bpy.data.objects.remove(ob, do_unlink=True)

AXES = {'x': 0, 'y': 1, 'z': 2}
axis = p.get('plane', {}).get('axis', 'x')
axis_i = AXES[axis]
coord = float(p.get('plane', {}).get('coord', 0.0))
keep_positive = p.get('plane', {}).get('keep', 'positive') == 'positive'
fill = bool(p.get('fill', True))

dg = bpy.context.evaluated_depsgraph_get()


def mesh_from_item(it):
    """Returns (mesh, center_x) in world space for the item source."""
    if it['source'] == 'object':
        ob = bpy.data.objects[it['name']]
        eo = ob.evaluated_get(dg)
        me = bpy.data.meshes.new_from_object(eo, preserve_all_data_layers=False, depsgraph=dg)
        me.transform(eo.matrix_world)
        return me
    if it['source'] == 'file':
        path = it['file'] if os.path.isabs(it['file']) else os.path.join(ROOT, it['file'])
        d = json.load(open(path, encoding='utf8'))
        pos, idx = d['positions'], d['indices']
        # SomaForge (x right, y up, z front) -> Blender (x, -z, y)
        verts = [(pos[i * 3], -pos[i * 3 + 2], pos[i * 3 + 1]) for i in range(len(pos) // 3)]
        faces = [(idx[i], idx[i + 1], idx[i + 2]) for i in range(0, len(idx), 3)]
        me = bpy.data.meshes.new('__sec_tmp__')
        me.from_pydata(verts, [], faces)
        me.update()
        return me
    raise ValueError('unknown source ' + str(it.get('source')))


for it in p.get('items', []):
    me = mesh_from_item(it)
    xs = [v.co.x for v in me.vertices]
    cx = 0.5 * (min(xs) + max(xs)) if xs else 0.0
    off = (float(it.get('x', 0.0)) - cx, float(it.get('y', 0.0)), float(it.get('z', 0.0)))
    me.transform(Matrix.Translation(Vector(off)))

    bm = bmesh.new()
    bm.from_mesh(me)
    bpy.data.meshes.remove(me)

    # Bisect with world-space plane; clear the side we drop.
    plane_co = Vector((0.0, 0.0, 0.0))
    shift_axis = float(it.get(axis, 0.0))
    plane_co[axis_i] = coord + shift_axis  # plane is relative to the item's recentred midline
    plane_no = Vector((0.0, 0.0, 0.0))
    plane_no[axis_i] = 1.0
    geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
    bmesh.ops.bisect_plane(
        bm, geom=geom, dist=1e-6,
        plane_co=plane_co, plane_no=plane_no,
        clear_outer=keep_positive,   # clear_outer drops the negative-normal side
        clear_inner=not keep_positive,
    )
    cap_faces = []
    if fill:
        bm.edges.ensure_lookup_table()
        cap_edges = [
            e for e in bm.edges
            if len(e.link_faces) == 1
            and abs((e.verts[0].co - plane_co).dot(plane_no)) < 1e-5
            and abs((e.verts[1].co - plane_co).dot(plane_no)) < 1e-5
        ]
        if cap_edges:
            res = bmesh.ops.holes_fill(bm, edges=cap_edges, sides=0)
            cap_faces = [f for f in res.get('faces', []) if f.is_valid]

    bm.faces.ensure_lookup_table()
    for f in bm.faces:
        f.material_index = 0
    cap_set = set(cap_faces)
    for f in bm.faces:
        if f in cap_set:
            f.material_index = 1

    out_me = bpy.data.meshes.new(it.get('out', 'SEC section'))
    bm.to_mesh(out_me)
    bm.free()
    out_me.materials.append(body_mat)
    out_me.materials.append(cap_mat)
    for poly in out_me.polygons:
        poly.use_smooth = poly.material_index == 0
    ob = bpy.data.objects.new(it.get('out', 'SEC section'), out_me)
    coll.objects.link(ob)
    bb = [Vector(c) for c in ob.bound_box]
    print('section', ob.name, 'v', len(out_me.vertices), 'f', len(out_me.polygons),
          'capFaces', len(cap_set), 'bbox x', round(min(v.x for v in bb), 3), round(max(v.x for v in bb), 3),
          'y', round(min(v.y for v in bb), 3), round(max(v.y for v in bb), 3),
          'z', round(min(v.z for v in bb), 3), round(max(v.z for v in bb), 3))
