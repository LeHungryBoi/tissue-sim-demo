# Body Reference Model

This folder contains four neutral-named glTF 2.0 exports of the **project-owned reference body model**, authored in-house by the project owner. No third-party character asset is involved.

- `0% Fat 0% Muscle.glb`
- `15% Fat 100% Muscle.glb`
- `45% Fat 110% Muscle.glb`
- `100% Fat 110% Muscle.glb`

## Ownership & usage

- The model and these exports are authored by the project owner and are owned by this project.
- They may be used, modified, and shipped inside SomaForge without restriction, including as the source of the skin topology template (`tools/skin-topology/buildSkinTemplate.mjs` → `src/anatomy/skinTopologyTemplateData.ts`).
- The files are ordered from left to right in the reference comparison:

| Export | Body state | Shape setup |
| --- | --- | --- |
| `0% Fat 0% Muscle.glb` | 0% fat, 0% muscle | Lean base body |
| `15% Fat 100% Muscle.glb` | 15% fat, 100% muscle | Muscular body |
| `45% Fat 110% Muscle.glb` | 45% fat, 110% muscle | Fat-muscular body |
| `100% Fat 110% Muscle.glb` | 100% fat, 110% muscle | Fat body with full Portly shape key |

The four exports share identical topology. Each GLB carries its active body shape keys as glTF morph targets with weights stored in `meshes[0].weights`; consumers must evaluate those targets (as `tools/skin-topology/buildSkinTemplate.mjs` and the exploration tools do) to recover the actual body state.

## Blender work file

The Blender work file (`body-reference-work.blend`) is a local working copy and is intentionally ignored by Git. The export script, documentation, and `.glb` deliverables are tracked. The Blender UI keeps a shared reference pose action for review; geometry state is stored per body mesh.

To adjust a body:

1. Select the character mesh.
2. Open `Properties > Object`.
3. Expand `Custom Properties`.
4. Adjust `Portly` and `Bodybuilder Size` (or edit the source shape keys directly).

## Export details

Each GLB contains:

- the body mesh and armature
- UV coordinates
- body shape keys exported as morph targets
- skinning and bone influences
- a shared pose sequence from frame `0` through frame `22`

The export script `export_body_references.py` rebuilds the four GLBs from the local work file, validates the preceding body's shape state, and keeps internal object/driver identifiers needed by the work file private to the local workflow. Internal names are not emitted into exported GLB names.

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

Each body has its own rig at X `0`, `3`, `6`, or `9`, sharing one saved pose action. Edit a frame in the Dope Sheet or Action Editor; each character keeps its own body shape values and mesh.

To rebuild every GLB from the saved work file:

```text
blender --background body-reference-work.blend --python export_body_references.py
```

After rebuilding, verify the four files and inspect each GLB JSON header:

```powershell
Get-ChildItem .\research\body-reference\*.glb
python -c "import json,pathlib,struct; [print(p.name, json.loads(p.read_bytes()[20:20+struct.unpack_from('<I',p.read_bytes(),12)[0]].decode())['asset']) for p in sorted(pathlib.Path('research/body-reference').glob('*.glb'))]"
```

No external texture files are emitted. Textures remain embedded in each GLB.
