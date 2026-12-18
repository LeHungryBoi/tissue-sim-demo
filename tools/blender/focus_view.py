import bpy, json, math, os
from mathutils import Euler

PARAMS = r'D:/Project/tissue-sim-demo/.playwright-cli/blender/view_params.json'
ROTS = {
    'front': (math.radians(90), 0, 0),
    'back': (math.radians(90), 0, math.radians(180)),
    'left': (math.radians(90), 0, math.radians(-90)),
    'right': (math.radians(90), 0, math.radians(90)),
    'threeq': (math.radians(85), 0, math.radians(-35)),
    'top': (0, 0, 0),
}

p = json.load(open(PARAMS, encoding='utf8'))
targets = p.get('targets')
if targets is not None:
    for o in bpy.context.scene.objects:
        if o.type in ('MESH', 'ARMATURE'):
            o.hide_set(not (o.name in targets))
if p.get('only') is not None:
    for o in bpy.context.scene.objects:
        if o.type in ('MESH', 'ARMATURE'):
            o.hide_set(o.name != p['only'])

area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
sp = area.spaces.active
r = sp.region_3d
r.view_perspective = p.get('persp', 'ORTHO')
r.view_location = p.get('loc', [0, 0, 0.8])
r.view_distance = p.get('dist', 2.0)
r.view_rotation = Euler(ROTS[p.get('rot', 'front')], 'XYZ').to_quaternion()
sp.shading.type = 'SOLID'
sp.shading.light = p.get('light', 'STUDIO')
if p.get('matcolor'):
    sp.shading.color_type = 'MATERIAL'
elif 'color' in p:
    sp.shading.color_type = 'SINGLE'
    sp.shading.single_color = p['color']
sp.overlay.show_wireframes = bool(p.get('wire', False))
sp.overlay.wireframe_threshold = 1.0
sp.overlay.show_floor = False
sp.overlay.show_axis_x = False
sp.overlay.show_axis_y = False
try:
    r.update()
except Exception:
    pass
try:
    bpy.ops.wm.redraw_timer(type='DRAW', iterations=1)
except Exception:
    pass
print('view', r.view_location[:], r.view_distance)
