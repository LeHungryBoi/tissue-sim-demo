import bpy
import os
import re
from math import radians
from mathutils import Matrix


SOURCE_PATH = "D:/DazContent/Genesis 8 Brute Maxx Comparison.blend"
FRESH_IMPORT_PATH = "D:/DazContent/fresh-body-reference-imports.blend"
OUTPUT_DIR = "D:/Project/tissue-sim-demo/research/body-reference"
WORK_PATH = f"{OUTPUT_DIR}/body-reference-work.blend"
SCRIPT_NAME = "body_reference_export.py"

REFERENCE_CONFIGS = (
    ("0% Fat 0% Muscle", "Base - 0% Fat 0% Muscle", 0.0, 0.0, 0.0),
    ("15% Fat 100% Muscle", "Character - 15% Fat 100% Muscle", 3.0, 0.15, 1.0),
    ("45% Fat 110% Muscle", "Character - 45% Fat 110% Muscle", 6.0, 0.45, 1.1),
    ("100% Fat 110% Muscle", "Character - 100% Fat 110% Muscle", 9.0, 1.0, 1.1),
)
PROPRIETARY_NAME_PATTERN = re.compile(
    r"Genesis8Male|The Brute 8|TheBrute8|Brute8|Genesis|Maxx|Daz",
    re.IGNORECASE,
)
CHARACTER_CONTROL_PROPERTY = "Character Control"


def fail(message):
    raise RuntimeError(message)


def move_to_collection(obj, collection):
    for current in list(obj.users_collection):
        current.objects.unlink(obj)
    collection.objects.link(obj)


def get_or_create_collection(name):
    collection = bpy.data.collections.get(name)
    if collection is None:
        collection = bpy.data.collections.new(name)
    if collection.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(collection)
    return collection


def ensure_collection_visible(collection):
    bpy.context.view_layer.update()

    def find_layer(layer_collection):
        if layer_collection.collection == collection:
            return layer_collection
        for child in layer_collection.children:
            found = find_layer(child)
            if found is not None:
                return found
        return None

    layer_collection = find_layer(bpy.context.view_layer.layer_collection)
    if layer_collection is not None:
        layer_collection.exclude = False
        layer_collection.hide_viewport = False
        return
    fail(f"Collection is not linked to the active view layer: {collection.name}")


def set_morph_slider(obj, name, value, maximum, description):
    obj[name] = value
    ui = obj.id_properties_ui(name)
    ui.update(
        min=0.0,
        max=maximum,
        soft_min=0.0,
        soft_max=maximum,
        description=description,
    )


def sanitize_name(name):
    return PROPRIETARY_NAME_PATTERN.sub("Character", name)


def sanitize_data_path(data_path):
    return PROPRIETARY_NAME_PATTERN.sub("Character", data_path)


def sanitize_export_metadata():
    for obj in bpy.data.objects:
        obj.name = sanitize_name(obj.name)
        if obj.type == "ARMATURE":
            obj.data.name = sanitize_name(obj.data.name)
        if obj.type != "MESH":
            continue

        obj.data.name = sanitize_name(obj.data.name)
        if obj.data.shape_keys is None:
            continue

        shape_keys = obj.data.shape_keys
        for shape_key in shape_keys.key_blocks:
            shape_key.name = sanitize_name(shape_key.name)

        if shape_keys.animation_data is not None:
            for driver in shape_keys.animation_data.drivers:
                driver.data_path = sanitize_data_path(driver.data_path)
                for variable in driver.driver.variables:
                    for target in variable.targets:
                        target.data_path = sanitize_data_path(target.data_path)

        if "CTRLMaxx" in obj:
            value = obj["CTRLMaxx"]
            obj[CHARACTER_CONTROL_PROPERTY] = value
            ui = obj.id_properties_ui(CHARACTER_CONTROL_PROPERTY)
            ui.update(
                min=0.0,
                max=1.0,
                soft_min=0.0,
                soft_max=1.0,
                description="Character control",
            )
            del obj["CTRLMaxx"]


def apply_reference_morph_values():
    for collection_name, _, _, fat, muscle in REFERENCE_CONFIGS:
        collection = bpy.data.collections[collection_name]
        mesh = next(obj for obj in collection.objects if obj.type == "MESH")
        rig = next(obj for obj in collection.objects if obj.type == "ARMATURE")
        set_morph_slider(mesh, "Portly", fat, 1.0, "Fat morph")
        set_morph_slider(mesh, "Bodybuilder Size", muscle, 1.2, "Muscle morph")
        set_morph_slider(rig, "Portly", fat, 1.0, "Fat morph")
        set_morph_slider(
            rig,
            "Bodybuilder Size",
            muscle,
            1.2,
            "Muscle morph",
        )
        if collection_name in ("45% Fat 110% Muscle", "100% Fat 110% Muscle"):
            set_morph_slider(
                mesh,
                CHARACTER_CONTROL_PROPERTY,
                1.0,
                1.0,
                "Character control",
            )


def is_workfile():
    return os.path.normcase(os.path.abspath(bpy.data.filepath)) == os.path.normcase(
        os.path.abspath(WORK_PATH)
    )


def append_fresh_imports():
    for object_name in (
        "The Brute 8",
        "The Brute 8 Mesh",
        "Maxx",
        "Maxx Mesh",
    ):
        bpy.ops.wm.append(
            filepath=f"{FRESH_IMPORT_PATH}/Object/{object_name}",
            directory=f"{FRESH_IMPORT_PATH}/Object",
            filename=object_name,
            link=False,
        )


def copy_morph_key(source_mesh, target_mesh, key_name, target_rig):
    source_shape_keys = source_mesh.data.shape_keys
    target_shape_keys = target_mesh.data.shape_keys
    if source_shape_keys is None or key_name not in source_shape_keys.key_blocks:
        fail(f"Missing source morph: {key_name}")
    if target_shape_keys is None:
        fail(f"Target mesh has no shape keys: {target_mesh.name}")

    source_key = source_shape_keys.key_blocks[key_name]
    target_key = target_shape_keys.key_blocks.get(key_name)
    if target_key is None:
        target_mesh.shape_key_add(name=key_name)
        target_key = target_shape_keys.key_blocks[key_name]

    target_key.relative_key = target_shape_keys.key_blocks["Basis"]
    target_key.slider_min = 0.0
    target_key.slider_max = 1.2
    coordinates = [coordinate for point in source_key.data for coordinate in point.co]
    target_key.data.foreach_set("co", coordinates)

    source_driver = next(
        (
            driver
            for driver in source_shape_keys.animation_data.drivers
            if driver.data_path == f'key_blocks["{key_name}"].value'
        ),
        None,
    )
    if source_driver is None:
        fail(f"Missing source morph driver: {key_name}")

    target_driver = next(
        (
            driver
            for driver in target_shape_keys.animation_data.drivers
            if driver.data_path == f'key_blocks["{key_name}"].value'
        ),
        None,
    )
    if target_driver is None:
        target_driver = target_shape_keys.animation_data.drivers.from_existing(
            src_driver=source_driver
        )

    for variable in target_driver.driver.variables:
        for target in variable.targets:
            if target.id == source_mesh.parent:
                target.id = target_rig


def retarget_shape_drivers(mesh, source_rig, shared_rig):
    if mesh.data.shape_keys is None or mesh.data.shape_keys.animation_data is None:
        return

    for driver in mesh.data.shape_keys.animation_data.drivers:
        for variable in driver.driver.variables:
            for target in variable.targets:
                if target.id_type == "ARMATURE":
                    if target.id == source_rig.data:
                        target.id = shared_rig.data
                    continue
                if target.id == source_rig:
                    if target.data_path in (
                        '["Portly"]',
                        '["Bodybuilder Size"]',
                        '["CTRLMaxx"]',
                        f'["{CHARACTER_CONTROL_PROPERTY}"]',
                    ):
                        target.id = mesh
                    else:
                        target.id = shared_rig


def copy_mesh(
    source_mesh,
    source_rig,
    shared_rig,
    collection,
    name,
    x,
    fat,
    muscle,
    character_control,
):
    mesh = source_mesh.copy()
    mesh.data = source_mesh.data.copy()
    mesh.name = name
    mesh.parent = shared_rig
    mesh.location = (0.0, 0.0, 0.0)
    mesh.matrix_parent_inverse = Matrix.Identity(4)
    bpy.context.collection.objects.link(mesh)

    for modifier in mesh.modifiers:
        if modifier.type == "ARMATURE":
            modifier.object = shared_rig

    retarget_shape_drivers(mesh, source_rig, shared_rig)
    if mesh.data.shape_keys and mesh.data.shape_keys.animation_data:
        mesh.data.shape_keys.animation_data.action = None

    if fat is not None:
        set_morph_slider(
            mesh,
            "Portly",
            fat,
            1.0,
            "Fat morph",
        )
        set_morph_slider(
            shared_rig,
            "Portly",
            fat,
            1.0,
            "Fat morph",
        )
    if muscle is not None:
        set_morph_slider(
            mesh,
            "Bodybuilder Size",
            muscle,
            1.2,
            "Muscle morph",
        )
        set_morph_slider(
            shared_rig,
            "Bodybuilder Size",
            muscle,
            1.2,
            "Muscle morph",
        )
    if character_control:
        set_morph_slider(
            mesh,
            CHARACTER_CONTROL_PROPERTY,
            1.0,
            1.0,
            "Character control",
        )
    copy_morph_key(
        bpy.data.objects["Base - 0% Fat / 0% Muscle"],
        mesh,
        "FBMPortly",
        shared_rig,
    )
    copy_morph_key(
        bpy.data.objects["Base - 0% Fat / 0% Muscle"],
        mesh,
        "FBMBodybuilderSize",
        shared_rig,
    )
    move_to_collection(mesh, collection)
    return mesh


def copy_shared_rig(source_rig, x, name, collection):
    rig = source_rig.copy()
    rig.data = source_rig.data.copy()
    rig.name = name
    rig.location = (x, 0.0, 0.0)
    rig["JCMs On"] = 1.0
    set_morph_slider(
        rig,
        "Portly",
        0.0,
        1.0,
        "Fat morph",
    )
    set_morph_slider(
        rig,
        "Bodybuilder Size",
        0.0,
        1.2,
        "Muscle morph",
    )
    bpy.context.collection.objects.link(rig)
    move_to_collection(rig, collection)

    if rig.data.animation_data is not None:
        for driver in rig.data.animation_data.drivers:
            for variable in driver.driver.variables:
                for target in variable.targets:
                    if target.id == source_rig:
                        target.id = rig
    return rig


def validate_source_models(source_meshes):
    required_shape_keys = {
        "0% Fat 0% Muscle": (),
        "15% Fat 100% Muscle": ("FBMTheBrute8", "FHMTheBrute8"),
        "45% Fat 110% Muscle": (
            "FBMTheBrute8",
            "FHMTheBrute8",
            "FBMMAXX",
            "FHMMAXX",
        ),
    }
    for collection_name, required_keys in required_shape_keys.items():
        mesh = bpy.data.objects.get(source_meshes[collection_name])
        if mesh is None or mesh.type != "MESH":
            fail(f"Missing source mesh: {collection_name}")
        if mesh.data.shape_keys is None:
            fail(f"Source mesh has no shape keys: {collection_name}")

        shape_keys = mesh.data.shape_keys.key_blocks
        for key_name in required_keys:
            if key_name not in shape_keys or shape_keys[key_name].value != 1.0:
                fail(
                    f"Source mesh does not match {collection_name}: "
                    f"missing or inactive {key_name}"
                )


POSES = (
    ("Rest", {}),
    (
        "Left Arm Overhead",
        {
            "lShldrBend": (radians(110.0), 0.0, 0.0),
            "lForearmBend": (radians(-20.0), 0.0, 0.0),
        },
    ),
    (
        "Right Arm Overhead",
        {
            "rShldrBend": (radians(110.0), 0.0, 0.0),
            "rForearmBend": (radians(-20.0), 0.0, 0.0),
        },
    ),
    (
        "Both Arms Overhead",
        {
            "lShldrBend": (radians(110.0), 0.0, 0.0),
            "rShldrBend": (radians(110.0), 0.0, 0.0),
            "lForearmBend": (radians(-20.0), 0.0, 0.0),
            "rForearmBend": (radians(-20.0), 0.0, 0.0),
        },
    ),
    (
        "Both Arms Lateral",
        {
            "lShldrBend": (0.0, 0.0, radians(90.0)),
            "rShldrBend": (0.0, 0.0, radians(-90.0)),
            "lForearmBend": (radians(-20.0), 0.0, 0.0),
            "rForearmBend": (radians(-20.0), 0.0, 0.0),
        },
    ),
    (
        "Both Elbows Flexed",
        {
            "lShldrBend": (radians(55.0), 0.0, 0.0),
            "rShldrBend": (radians(55.0), 0.0, 0.0),
            "lForearmBend": (radians(-135.0), 0.0, 0.0),
            "rForearmBend": (radians(-135.0), 0.0, 0.0),
        },
    ),
    (
        "Left Arm Cross-Body",
        {
            "lShldrBend": (radians(70.0), 0.0, radians(-55.0)),
            "lForearmBend": (radians(-110.0), 0.0, 0.0),
            "rShldrBend": (radians(35.0), 0.0, 0.0),
        },
    ),
    (
        "Right Arm Cross-Body",
        {
            "rShldrBend": (radians(70.0), 0.0, radians(55.0)),
            "rForearmBend": (radians(-110.0), 0.0, 0.0),
            "lShldrBend": (radians(35.0), 0.0, 0.0),
        },
    ),
    (
        "Both Hips Flexed",
        {
            "lThighBend": (radians(-90.0), 0.0, 0.0),
            "rThighBend": (radians(-90.0), 0.0, 0.0),
            "lShin": (radians(90.0), 0.0, 0.0),
            "rShin": (radians(90.0), 0.0, 0.0),
        },
    ),
    (
        "Both Hips Extended",
        {
            "lThighBend": (radians(35.0), 0.0, 0.0),
            "rThighBend": (radians(35.0), 0.0, 0.0),
            "lShin": (radians(-15.0), 0.0, 0.0),
            "rShin": (radians(-15.0), 0.0, 0.0),
        },
    ),
    (
        "Hip Abduction",
        {
            "lThighBend": (0.0, 0.0, radians(55.0)),
            "rThighBend": (0.0, 0.0, radians(-55.0)),
            "lShin": (radians(10.0), 0.0, 0.0),
            "rShin": (radians(10.0), 0.0, 0.0),
        },
    ),
    (
        "Left Lunge",
        {
            "lThighBend": (radians(-75.0), 0.0, 0.0),
            "lShin": (radians(100.0), 0.0, 0.0),
            "rThighBend": (radians(35.0), 0.0, 0.0),
            "rShin": (radians(-20.0), 0.0, 0.0),
        },
    ),
    (
        "Right Lunge",
        {
            "rThighBend": (radians(-75.0), 0.0, 0.0),
            "rShin": (radians(100.0), 0.0, 0.0),
            "lThighBend": (radians(35.0), 0.0, 0.0),
            "lShin": (radians(-20.0), 0.0, 0.0),
        },
    ),
    (
        "Deep Squat",
        {
            "lThighBend": (radians(-110.0), 0.0, 0.0),
            "rThighBend": (radians(-110.0), 0.0, 0.0),
            "lShin": (radians(130.0), 0.0, 0.0),
            "rShin": (radians(130.0), 0.0, 0.0),
            "abdomenLower": (radians(-10.0), 0.0, 0.0),
        },
    ),
    (
        "Torso Forward Bend",
        {
            "abdomenLower": (radians(-25.0), 0.0, 0.0),
            "abdomenUpper": (radians(-25.0), 0.0, 0.0),
            "chestLower": (radians(-15.0), 0.0, 0.0),
            "chestUpper": (radians(-15.0), 0.0, 0.0),
        },
    ),
    (
        "Torso Backward Bend",
        {
            "abdomenLower": (radians(22.0), 0.0, 0.0),
            "abdomenUpper": (radians(22.0), 0.0, 0.0),
            "chestLower": (radians(15.0), 0.0, 0.0),
            "chestUpper": (radians(15.0), 0.0, 0.0),
        },
    ),
    (
        "Torso Left Twist",
        {
            "abdomenLower": (0.0, 0.0, radians(-25.0)),
            "abdomenUpper": (0.0, 0.0, radians(-25.0)),
            "chestLower": (0.0, 0.0, radians(-35.0)),
            "chestUpper": (0.0, 0.0, radians(-35.0)),
            "neckLower": (0.0, 0.0, radians(15.0)),
            "neckUpper": (0.0, 0.0, radians(15.0)),
        },
    ),
    (
        "Torso Right Twist",
        {
            "abdomenLower": (0.0, 0.0, radians(25.0)),
            "abdomenUpper": (0.0, 0.0, radians(25.0)),
            "chestLower": (0.0, 0.0, radians(35.0)),
            "chestUpper": (0.0, 0.0, radians(35.0)),
            "neckLower": (0.0, 0.0, radians(-15.0)),
            "neckUpper": (0.0, 0.0, radians(-15.0)),
        },
    ),
    (
        "Torso Left Side Bend",
        {
            "abdomenLower": (0.0, radians(-25.0), 0.0),
            "abdomenUpper": (0.0, radians(-25.0), 0.0),
            "chestLower": (0.0, radians(-30.0), 0.0),
            "chestUpper": (0.0, radians(-30.0), 0.0),
        },
    ),
    (
        "Torso Right Side Bend",
        {
            "abdomenLower": (0.0, radians(25.0), 0.0),
            "abdomenUpper": (0.0, radians(25.0), 0.0),
            "chestLower": (0.0, radians(30.0), 0.0),
            "chestUpper": (0.0, radians(30.0), 0.0),
        },
    ),
    (
        "Combined Upper-Body Extreme",
        {
            "lShldrBend": (radians(100.0), 0.0, radians(25.0)),
            "rShldrBend": (radians(75.0), 0.0, radians(-35.0)),
            "lForearmBend": (radians(-125.0), 0.0, 0.0),
            "rForearmBend": (radians(-85.0), 0.0, 0.0),
            "abdomenUpper": (radians(-18.0), radians(15.0), radians(-18.0)),
            "chestUpper": (radians(-12.0), radians(20.0), radians(-25.0)),
            "neckUpper": (radians(10.0), 0.0, radians(12.0)),
        },
    ),
    (
        "Combined Lower-Body Extreme",
        {
            "lThighBend": (radians(-95.0), 0.0, radians(25.0)),
            "rThighBend": (radians(25.0), 0.0, radians(-20.0)),
            "lShin": (radians(115.0), 0.0, 0.0),
            "rShin": (radians(-25.0), 0.0, 0.0),
            "pelvis": (radians(-8.0), 0.0, radians(10.0)),
            "abdomenLower": (radians(-12.0), radians(10.0), radians(8.0)),
        },
    ),
    (
        "Full Combined Extreme",
        {
            "lShldrBend": (radians(95.0), 0.0, radians(20.0)),
            "rShldrBend": (radians(70.0), 0.0, radians(-30.0)),
            "lForearmBend": (radians(-120.0), 0.0, 0.0),
            "rForearmBend": (radians(-80.0), 0.0, 0.0),
            "lThighBend": (radians(-85.0), 0.0, radians(20.0)),
            "rThighBend": (radians(20.0), 0.0, radians(-15.0)),
            "lShin": (radians(105.0), 0.0, 0.0),
            "rShin": (radians(-20.0), 0.0, 0.0),
            "pelvis": (radians(-6.0), 0.0, radians(8.0)),
            "abdomenLower": (radians(-15.0), radians(12.0), radians(10.0)),
            "abdomenUpper": (radians(-18.0), radians(15.0), radians(-15.0)),
            "chestUpper": (radians(-12.0), radians(18.0), radians(-20.0)),
            "neckUpper": (radians(8.0), 0.0, radians(10.0)),
        },
    ),
)


def create_shared_pose_action(rigs):
    action = bpy.data.actions.new("Reference Pose - Shared")
    for rig in rigs:
        if rig.animation_data is None:
            rig.animation_data_create()
        rig.animation_data.action = action

        for bone in rig.pose.bones:
            bone.rotation_mode = "XYZ"
            bone.rotation_euler = (0.0, 0.0, 0.0)

        for frame, (_, rotations) in enumerate(POSES):
            for bone in rig.pose.bones:
                bone.rotation_euler = rotations.get(
                    bone.name,
                    (0.0, 0.0, 0.0),
                )
                bone.keyframe_insert(data_path="rotation_euler", frame=frame)

    for layer in action.layers:
        for strip in layer.strips:
            for channelbag in strip.channelbags:
                for fcurve in channelbag.fcurves:
                    for keyframe in fcurve.keyframe_points:
                        keyframe.interpolation = "CONSTANT"

    return action


def add_timeline_markers():
    scene = bpy.context.scene
    scene.frame_start = 0
    scene.frame_end = len(POSES) - 1
    scene.frame_set(0)
    markers = scene.timeline_markers
    markers.clear()
    for frame, (name, _) in enumerate(POSES):
        markers.new(name, frame=frame)


def save_export_metadata():
    scene = bpy.context.scene
    scene["body_reference_format"] = "GLB"
    scene["body_reference_frame_start"] = 0
    scene["body_reference_frame_end"] = len(POSES) - 1
    scene["body_reference_export_animations"] = True
    scene["body_reference_export_morph_targets"] = True
    scene["body_reference_export_skins"] = True
    scene["body_reference_export_uvs"] = True
    scene["body_reference_export_materials"] = False
    scene["body_reference_export_external_texture_files"] = False
    scene["body_reference_shared_pose_action"] = "Reference Pose - Shared"
    scene["body_reference_pose"] = "shared corrective-pose sequence"
    scene["body_reference_pose_count"] = len(POSES)
    scene["body_reference_morph_sampling"] = "23 frame driver bake"
    scene["body_reference_corrective_morphs"] = "enabled"


def create_export_mesh(mesh, rig):
    export_mesh = mesh.copy()
    export_mesh.data = mesh.data.copy()
    export_mesh.name = mesh.name
    export_mesh.parent = rig
    export_mesh.location = (0.0, 0.0, 0.0)
    export_mesh.matrix_parent_inverse = Matrix.Identity(4)
    bpy.context.collection.objects.link(export_mesh)

    for modifier in export_mesh.modifiers:
        if modifier.type == "ARMATURE":
            modifier.object = rig

    if export_mesh.data.shape_keys is None:
        return export_mesh

    shape_keys = export_mesh.data.shape_keys
    driver_key_names = []
    for driver in shape_keys.animation_data.drivers:
        prefix = 'key_blocks["'
        suffix = '"].value'
        if driver.data_path.startswith(prefix) and driver.data_path.endswith(suffix):
            driver_key_names.append(
                driver.data_path[len(prefix) : -len(suffix)]
            )

    sampled_values = []
    for frame in range(len(POSES)):
        bpy.context.scene.frame_set(frame)
        bpy.context.view_layer.update()
        sampled_values.append(
            [
                shape_keys.key_blocks[key_name].value
                for key_name in driver_key_names
            ]
        )

    shape_keys.animation_data_clear()
    for frame, values in enumerate(sampled_values):
        for key_name, value in zip(driver_key_names, values):
            key = shape_keys.key_blocks[key_name]
            key.value = value
            key.keyframe_insert(data_path="value", frame=frame)

    for layer in shape_keys.animation_data.action.layers:
        for strip in layer.strips:
            for channelbag in strip.channelbags:
                for fcurve in channelbag.fcurves:
                    for keyframe in fcurve.keyframe_points:
                        keyframe.interpolation = "LINEAR"

    return export_mesh


def export_character(mesh, rig, filename):
    export_mesh = create_export_mesh(mesh, rig)
    bpy.ops.object.select_all(action="DESELECT")
    export_mesh.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig

    bpy.ops.export_scene.gltf(
        filepath=f"{OUTPUT_DIR}/{filename}.glb",
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_animations=True,
        export_animation_mode="ACTIVE_ACTIONS",
        export_frame_range=True,
        export_nla_strips=False,
        export_force_sampling=True,
        export_skins=True,
        export_all_influences=True,
        export_morph=True,
        export_morph_normal=False,
        export_morph_tangent=False,
        export_morph_animation=True,
        export_morph_reset_sk_data=False,
        export_materials="NONE",
        export_unused_images=False,
        export_unused_textures=False,
        export_optimize_animation_size=False,
    )

    bpy.data.objects.remove(export_mesh, do_unlink=True)


def build_workfile():
    bpy.ops.wm.open_mainfile(filepath=SOURCE_PATH)

    for stale_name in (
        "Maxx.glb",
        "big-body-100-fat.glb",
        "brute-15-fat.glb",
        "genesis8-base.glb",
        "maxx-45-fat.glb",
    ):
        stale_path = f"{OUTPUT_DIR}/{stale_name}"
        if os.path.exists(stale_path):
            os.remove(stale_path)

    append_fresh_imports()

    source_meshes = {
        "0% Fat 0% Muscle": "Base - 0% Fat / 0% Muscle",
        "15% Fat 100% Muscle": "The Brute 8 Mesh",
        "45% Fat 110% Muscle": "Maxx Mesh",
    }
    source_rigs = {
        "0% Fat 0% Muscle": "Base ARMATURE - 0% Fat / 0% Muscle",
        "15% Fat 100% Muscle": "The Brute 8",
        "45% Fat 110% Muscle": "Maxx",
    }
    validate_source_models(source_meshes)

    meshes = {}
    body_rigs = {}
    for collection_name, mesh_name, x, fat, muscle in REFERENCE_CONFIGS:
        collection = get_or_create_collection(collection_name)
        ensure_collection_visible(collection)
        source_rig = bpy.data.objects[
            source_rigs.get(collection_name, source_rigs["45% Fat 110% Muscle"])
        ]
        rig_name = (
            source_rig.name
            if collection_name == "0% Fat 0% Muscle"
            else f"{source_rig.name} - {collection_name}"
        )
        shared_rig = copy_shared_rig(source_rig, x, rig_name, collection)
        if shared_rig.animation_data is None:
            shared_rig.animation_data_create()
        shared_rig.animation_data.action = None
        body_rigs[collection_name] = shared_rig

        source_mesh_name = source_meshes.get(collection_name)
        source_mesh = (
            bpy.data.objects.get(source_mesh_name)
            if source_mesh_name is not None
            else None
        )

        if collection_name == "100% Fat 110% Muscle":
            source_mesh = bpy.data.objects["Maxx Mesh"]
            source_rig = bpy.data.objects["Maxx"]

        if source_mesh is None or source_rig is None:
            fail(f"Missing source character: {collection_name}")

        meshes[collection_name] = copy_mesh(
            source_mesh,
            source_rig,
            shared_rig,
            collection,
            mesh_name,
            x,
            fat,
            muscle,
            collection_name in ("45% Fat 110% Muscle", "100% Fat 110% Muscle"),
        )

    shared_action = create_shared_pose_action(list(body_rigs.values()))

    current_objects = {*body_rigs.values(), *meshes.values()}
    for obj in list(bpy.data.objects):
        if obj not in current_objects:
            bpy.data.objects.remove(obj, do_unlink=True)

    collection_names = {item[0] for item in REFERENCE_CONFIGS}
    for collection in list(bpy.data.collections):
        if collection.name not in collection_names:
            bpy.data.collections.remove(collection)

    for collection_name, _, _, _, _ in REFERENCE_CONFIGS:
        collection = bpy.data.collections.get(collection_name)
        if collection is None:
            fail(f"Reference collection missing after cleanup: {collection_name}")
        print(
            "REFERENCE_COLLECTION",
            collection_name,
            [obj.name for obj in collection.objects],
        )

    for action in list(bpy.data.actions):
        if action != shared_action:
            bpy.data.actions.remove(action)

    add_timeline_markers()
    save_export_metadata()
    sanitize_export_metadata()

    script_text = bpy.data.texts.get(SCRIPT_NAME)
    if script_text is None:
        script_text = bpy.data.texts.new(SCRIPT_NAME)
    script_text.clear()
    script_text.write(open(bpy.path.abspath(__file__), "r", encoding="utf-8").read())
    bpy.ops.wm.save_as_mainfile(filepath=WORK_PATH)

    for collection_name, _, _, _, _ in REFERENCE_CONFIGS:
        export_character(
            meshes[collection_name],
            body_rigs[collection_name],
            collection_name,
        )


def export_from_workfile():
    bpy.context.scene.frame_start = 0
    bpy.context.scene.frame_end = len(POSES) - 1
    bpy.context.scene.frame_set(0)

    sanitize_export_metadata()
    apply_reference_morph_values()
    bpy.ops.wm.save_as_mainfile(filepath=WORK_PATH)

    for collection_name, _, _, _, _ in REFERENCE_CONFIGS:
        collection = get_or_create_collection(collection_name)
        mesh = next(obj for obj in collection.objects if obj.type == "MESH")
        shared_rig = next(
            obj for obj in collection.objects if obj.type == "ARMATURE"
        )
        export_character(mesh, shared_rig, collection_name)


if is_workfile():
    export_from_workfile()
else:
    build_workfile()
