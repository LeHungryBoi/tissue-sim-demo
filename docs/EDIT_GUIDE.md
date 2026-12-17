# Edit Guide

Find the task you want to do, then open only the files listed. Read the file's
header banner first. Do not open unlisted files "just in case."

Each row names the file to edit. Files in `src/anatomy/` and `src/scene/` carry a
header banner that repeats this routing.

## Change a task → edit this file

| I want to change | Edit | Do not edit |
|---|---|---|
| Body mass densities (fat, muscle, bone kg/m³) | `src/anatomy/bodyWeight.ts` | `types.ts` |
| Whole-body snapshot assembly order | `src/anatomy/anatomyBuilder.ts` | any single builder |
| Fat voxel generation / placement | `src/anatomy/voxelizer.ts` | `anatomyBuilder.ts` |
| Current fat solver (XPBD) | `src/anatomy/xpbdFatSolver.ts` | `legacyFatSolver.ts` |
| Default fat simulation step | `src/anatomy/softBody.ts` | `legacySoftBody.ts` |
| Fascia mesh topology | `src/anatomy/fascia.ts` | `fasciaTracts.ts` |
| Fascia stiffness, tract rules | `src/anatomy/fasciaTracts.ts` | `fascia.ts` |
| Public export added | `src/anatomy/index.ts` | implementation files |
| Muscle contraction / bulge during motion | `src/anatomy/musclePhysics.ts` | `muscleDeformation.ts` |
| Muscle mesh shape | `src/anatomy/muscleGeometry.ts` | `muscles.ts` |
| Muscle station layout and defaults | `src/anatomy/muscles.ts` | `musclePresets*.ts` |
| Per-muscle preset values (arm / lower / upper) | `src/anatomy/musclePresetsArm.ts`, `musclePresetsLower.ts`, `musclePresetsUpper.ts` | `muscles.ts` |
| Muscle SDF evaluation | `src/anatomy/muscleSdf.ts` | `meshSdf.ts` |
| Progress-blended scaling math | `src/anatomy/math.ts` | `skeleton.ts` |
| Skeleton joints and bones | `src/anatomy/skeleton.ts` | `osteologySdf.ts` |
| Osteology (bone/knee) SDF and visceral core | `src/anatomy/osteologySdf.ts` | `skeleton.ts` |
| Outer skin cage ring presets (11 torso / 9 arm / 9 leg) & multi-stop morph targets | `src/anatomy/skinPresets.ts`, `src/anatomy/skinMorphTargets.ts` | `skinEnvelope.ts` |
| Skin envelope, torso 8-way slices, chest/glute mounds | `src/anatomy/skinEnvelope.ts`, `skinEnvelopeMounds.ts`, `skinTorsoSlice.ts` | `skinMesh.ts` |
| Final skinned mesh assembly | `src/anatomy/skinMesh.ts` | `skinEnvelope.ts` |
| Skin bone binding per vertex | `src/anatomy/skinMeshVertexBindings.ts` | `skinZoneRules.ts` |
| Skin 5-region compartment rules (torso/arms/legs) | `src/anatomy/skinZoneRules.ts` | `skinMeshVertexBindings.ts` |
| Skin binding smoothing | `src/anatomy/skinBindingSmoothing.ts` | `skinMeshVertexBindings.ts` |
| Skin <-> fat stretch coupling | `src/anatomy/skinStretchCoupling.ts` | `skinDeformation.ts` |
| Self-collision proxies & joint-crease relaxation | `src/anatomy/selfCollision.ts` | `xpbdFatSolver.ts` |
| Skin deformation per frame | `src/anatomy/skinDeformation.ts` | `skinMesh.ts` |
| Skin SDF proxies | `src/anatomy/skinSdf.ts` | `meshSdf.ts` |
| Animations (each animation has its own file) | `src/anatomy/animations/` (`index.ts` registry + `<name>.ts`) | `skeleton.ts` |
| Arm swing / shoulder girdle kinematics (run, walk) | `src/anatomy/animations/armSolver.ts` | `skeleton.ts` |
| Static extreme poses (`legsDown`, `armSweep`, `armUpBack`) | `src/anatomy/staticPoses.ts` | `animations/run.ts` |
| Poke probe and fat physics defaults | `src/anatomy/pokeProbe.ts` | `softBody.ts` |
| Surface Nets extraction | `src/anatomy/surfaceNets.ts` | `meshSdf.ts` |
| Granular CLI simulation & pose visual inspector | `tools/inspect-sim.mjs` | `useEditorTestBridge.ts` |
| Osteology & knee cartilage 3D meshes | `src/scene/armatureGeometry.ts` | `osteologyBuilders.ts` |
| Viewport scene construction | `src/scene/viewportSceneSetup.ts` | `viewportFrameStep.ts` |
| Per-frame viewport update | `src/scene/viewportFrameStep.ts` | `viewportSceneSetup.ts` |
| Camera navigation gestures (Shift+Right-Click sets manual orbit pivot) | `src/scene/blenderControls.ts`, `src/scene/RunnerViewportControls.ts`, `src/scene/orbitPivot.ts` | `viewportPointerController.ts` |
| Pointer / raycast interaction (paint, poke, handle drag) | `src/scene/viewportPointerController.ts` | `blenderControls.ts` |
| Handle meshes and gizmos | `src/scene/viewportHandles.ts`, `src/scene/viewportGizmos.ts` | `viewportSceneSetup.ts` |
| Layer visibility sync | `src/scene/viewportLayerSync.ts` | `viewportHandles.ts` |
| Public scene export added | `src/scene/index.ts` | implementation files |

## Legacy files

`legacyFatSolver.ts` and `legacySoftBody.ts` are kept only for reference. Do not edit them to
change current behavior; edit the current file named in the table above. All tissue physics
and mesh deformation compute runs on CPU/WASM; WebGL is reserved for rendering.

## Anything not listed

If your task is not in the table, read `src/anatomy/index.ts` to find the
owning module, then read that module's banner before editing.

## Body-weight fence

Changes that alter body mass must pass `npm test`. The fixture is
`tests/fixtures/body-weight-reference.json`. Do not raise the tolerance; see
`AGENTS.md`.
