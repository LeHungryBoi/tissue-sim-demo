"""Dump the live 3D viewport camera + visible mesh triangles for offline depth rasterization.

Run after focus_view.py has framed the scene:
  node tools/blender/blender-rpc.mjs exec --file tools/blender/dump_depth_scene.py
Writes .playwright-cli/blender/depth_scene.json
"""
import bpy, json, os

ROOT = r'D:/Project/tissue-sim-demo'
OUT = os.path.join(ROOT, '.playwright-cli', 'blender', 'depth_scene.json')

area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
region = next(r for r in area.regions if r.type == 'WINDOW')
sp = area.spaces.active
rv = sp.region_3d

dg = bpy.context.evaluated_depsgraph_get()
verts = []
tris = []
objects = []
for ob in bpy.context.scene.objects:
    if ob.type != 'MESH' or not ob.visible_get():
        continue
    eo = ob.evaluated_get(dg)
    me = eo.to_mesh()
    me.calc_loop_triangles()
    mw = eo.matrix_world
    base = len(verts) // 3
    for v in me.vertices:
        w = mw @ v.co
        verts.extend((float(w.x), float(w.y), float(w.z)))
    for lt in me.loop_triangles:
        a, b, c = lt.vertices
        tris.extend((a + base, b + base, c + base))
    objects.append({'name': ob.name, 'verts': len(me.vertices), 'tris': len(me.loop_triangles)})
    eo.to_mesh_clear()

data = {
    'viewport': {'width': int(region.width), 'height': int(region.height)},
    'view_matrix': [list(row) for row in rv.view_matrix],
    'lens_mm': float(sp.lens),
    'sensor_width_mm': 36.0,
    'view_perspective': rv.view_perspective,
    'view_location': list(rv.view_location),
    'view_distance': float(rv.view_distance),
    'objects': objects,
    'verts': verts,
    'tris': tris,
}
with open(OUT, 'w', encoding='utf8') as f:
    json.dump(data, f)
print('dumped depth scene:', objects, 'verts', len(verts) // 3, 'tris', len(tris) // 3,
      'viewport', region.width, 'x', region.height, 'lens', sp.lens, 'persp', rv.view_perspective)
