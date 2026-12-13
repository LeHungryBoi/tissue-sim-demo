# Body Reference Exports

This folder contains four neutral-named glTF 2.0 body references:

- `0% Fat 0% Muscle.glb`
- `15% Fat 100% Muscle.glb`
- `45% Fat 110% Muscle.glb`
- `100% Fat 110% Muscle.glb`

The files are ordered from left to right in the reference comparison:

| Export | Body state | Source character |
| --- | --- | --- |
| `0% Fat 0% Muscle.glb` | 0% fat, 0% muscle | Basic Genesis 8 |
| `15% Fat 100% Muscle.glb` | 15% fat, 100% muscle | Brute 8 |
| `45% Fat 110% Muscle.glb` | 45% fat, 110% muscle | Maxx |
| `100% Fat 110% Muscle.glb` | 100% fat, 110% muscle | Maxx with the full Portly slider |

The source-character column records the visual identity for maintainers. It is
not copied into an exported GLB filename or GLB metadata.

The export script opens `D:\DazContent\Genesis 8 Brute Maxx Comparison.blend`
and uses the source collection meshes directly. It does not replace the 45%
Maxx state with a newly imported mesh. The 100% state is copied from the source
45% Maxx mesh and only its Portly slider is changed to 100%.

Before copying, the script validates that the 15% source has its Brute 8 shape
keys active and that the 45% source has both its Brute 8 and Maxx shape keys
active. A mismatch stops the rebuild instead of exporting an incorrect body.

The Blender work file is intentionally ignored by Git. The export script,
documentation, and `.glb` deliverables are tracked. The source character,
source file, and source import path are maintained in the local work-flow
script.

## Blender UI

Each body has a rig object at its comparison X position. All four rig objects
use the same `Reference Pose - Shared` action. The rig objects are named
`Shared Reference Rig` and `Shared Reference Rig - <body state>`. Each mesh
owns its own `Portly`,
`Bodybuilder Size`, and, for the two Maxx-derived bodies, `Character Control`
custom properties.

To adjust a body:

1. Select the character mesh.
2. Open `Properties > Object`.
3. Expand `Custom Properties`.
4. Adjust `Portly` and `Bodybuilder Size`.

The source importer's native morph controls remain available under its
runtime panel when the importer add-on is enabled. Those source-specific names
are not emitted in the GLB exports.

## Export details

Each GLB contains:

- the character mesh and armature
- UV coordinates
- all imported morph targets
- skinning and bone influences
- a shared pose sequence from frame `0` through frame `22`
- corrective joint morph drivers evaluated at the pose frames

Before export, the script replaces source-specific names in mesh data and
shape-key metadata with neutral character names. This removes the source
brand, character name, and base-model name from GLB metadata while preserving
the mesh, morph targets, drivers, and animation.

The sequence contains neutral, upper-body, lower-body, torso, and combined
extreme poses. It exercises the imported joint corrective morphs at every
named timeline frame. The exported animation uses the glTF morph-target
animation and skinned-bone animation channels.

The shared rig has `JCMs On` enabled. This is required for the imported
corrective-morph drivers to evaluate during pose playback and export.

For export, the script creates a temporary mesh copy and samples every
corrective-morph driver at all 23 frames. It bakes those values into the copy,
leaving the saved work file and its live drivers unchanged. This preserves the
pose sequence and corrective deformation in the GLB.

## Maintain the reference

Open `body-reference-work.blend`. The scene timeline is set to frames `0`
through `22`, with one named marker per pose:

| Frame | Pose |
| --- | --- |
| 0 | Rest |
| 1 | Left Arm Overhead |
| 2 | Right Arm Overhead |
| 3 | Both Arms Overhead |
| 4 | Both Arms Lateral |
| 5 | Both Elbows Flexed |
| 6 | Left Arm Cross-Body |
| 7 | Right Arm Cross-Body |
| 8 | Both Hips Flexed |
| 9 | Both Hips Extended |
| 10 | Hip Abduction |
| 11 | Left Lunge |
| 12 | Right Lunge |
| 13 | Deep Squat |
| 14 | Torso Forward Bend |
| 15 | Torso Backward Bend |
| 16 | Torso Left Twist |
| 17 | Torso Right Twist |
| 18 | Torso Left Side Bend |
| 19 | Torso Right Side Bend |
| 20 | Combined Upper-Body Extreme |
| 21 | Combined Lower-Body Extreme |
| 22 | Full Combined Extreme |

Frame `22` combines the upper and lower extremes so the full rig is exercised
in a single pose.

Each body has its own rig at X `0`, `3`, `6`, or `9`, and all four rigs use one
saved action named `Reference Pose - Shared`. The action is posed once; every
body reuses the same bone transforms and corrective-morph evaluation. The rig
position moves with its mesh, preventing pose-dependent drift. Edit a frame in
the Dope Sheet or Action Editor. Each character keeps its own body morph values
and mesh.

The export table is the source of truth for the left-to-right body order and
source mesh:

- `0% Fat 0% Muscle`: `Base - 0% Fat / 0% Muscle`
- `15% Fat 100% Muscle`: `Character - 15% Fat / 100% Muscle`
- `45% Fat 110% Muscle`: `Character - 45% Fat / 110% Muscle`
- `100% Fat 110% Muscle`: copy of `Character - 45% Fat / 110% Muscle`

To rebuild every GLB from the saved work file, open the Text Editor, select
`body_reference_export.py`, and choose **Run Script**:

```text
blender --background body-reference-work.blend --python export_body_references.py
```

The script is stored inside the `.blend` file as `body_reference_export.py` and
also exists beside it as a local source file. It reads the saved shared action,
rebuilds the four GLB files, sanitizes exported names, and saves the work file
again. Scene custom properties record the export format, frame range, included
data, embedded texture policy, and corrective-pose description.

After rebuilding, verify the four files and inspect each GLB JSON header:

```powershell
Get-ChildItem .\research\body-reference\*.glb
python -c "import json,pathlib,struct; [print(p.name, json.loads(p.read_bytes()[20:20+struct.unpack_from('<I',p.read_bytes(),12)[0]].decode())['asset']) for p in sorted(pathlib.Path('research/body-reference').glob('*.glb'))]"
```

The filename list must contain exactly the four neutral names above. No GLB
JSON string may contain the source brand, `Genesis`, `Maxx`, or `Brute`.

No external texture files are emitted. Textures remain embedded in each GLB.
