"""Import mesh JSONs ({label, positions, indices}) into the open Blender scene.

Params file: .playwright-cli/blender/import_meshes.json
  {"color": [0.8, 0.55, 0.5], "items": [{"file": "path.json", "x": 12, "name": "optional"}]}
Positions are SomaForge (x right, y up, z toward viewer) mapped to Blender (x, -z, y).
"""
import bpy, json, os

ROOT = r'D:/Project/tissue-sim-demo'
PARAMS = os.path.join(ROOT, '.playwright-cli/blender/import_meshes.json')

p = json.load(open(PARAMS, encoding='utf8'))
coll = bpy.data.collections.get('LAB') or bpy.data.collections.new('LAB')
if coll.name not in bpy.context.scene.collection.children:
    bpy.context.scene.collection.children.link(coll)
mat = bpy.data.materials.get('LabMat') or bpy.data.materials.new('LabMat')
c = p.get('color', [0.78, 0.62, 0.55])
mat.diffuse_color = (c[0], c[1], c[2], 1)

for it in p['items']:
    path = it['file'] if os.path.isabs(it['file']) else os.path.join(ROOT, it['file'])
    d = json.load(open(path, encoding='utf8'))
    name = it.get('name') or d.get('label') or os.path.splitext(os.path.basename(path))[0]
    old = bpy.data.objects.get(name)
    if old:
        bpy.data.objects.remove(old, do_unlink=True)
    pos = d['positions']
    idx = d['indices']
    off = it.get('x', 0.0)
    oy = it.get('y', 0.0)
    verts = [(pos[i * 3] + off, -pos[i * 3 + 2] + oy, pos[i * 3 + 1]) for i in range(len(pos) // 3)]
    faces = [(idx[i], idx[i + 1], idx[i + 2]) for i in range(0, len(idx), 3)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    for poly in me.polygons:
        poly.use_smooth = True
    me.materials.append(mat)
    print('imported', name, len(verts), len(faces))
