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
| Skeleton joints and bones | `src/anatomy/skeleton.ts` | `osteologySdf.ts` |
| Osteology (bone) SDF and visceral core | `src/anatomy/osteologySdf.ts` | `skeleton.ts` |
| Outer skin shape (cage) | `src/anatomy/skinCage.ts` | `skinCageRings.ts` |
| Skin ring geometry | `src/anatomy/skinCageRings.ts` | `skinCage.ts` |
| Skin envelope / muscle clearance | `src/anatomy/skinEnvelope.ts` | `skinMesh.ts` |
| Final skinned mesh assembly | `src/anatomy/skinMesh.ts` | `skinEnvelope.ts` |
| Skin bone binding per vertex | `src/anatomy/skinMeshVertexBindings.ts` | `skinZoneRules.ts` |
| Skin zone rules (which bones a region may use) | `src/anatomy/skinZoneRules.ts` | `skinMeshVertexBindings.ts` |
| Skin binding smoothing | `src/anatomy/skinBindingSmoothing.ts` | `skinMeshVertexBindings.ts` |
| Skin deformation per frame | `src/anatomy/skinDeformation.ts` | `skinMesh.ts` |
| Skin presets (default body shapes) | `src/anatomy/skinPresets.ts` | `skinCage.ts` |
| Skin SDF proxies | `src/anatomy/skinSdf.ts` | `meshSdf.ts` |
| Run cycle / gait timing | `src/anatomy/runCycle.ts` | `skeleton.ts` |
| Poke probe and fat physics defaults | `src/anatomy/pokeProbe.ts` | `softBody.ts` |
| Surface Nets extraction | `src/anatomy/surfaceNets.ts` | `meshSdf.ts` |
| Subdivision of the skin cage | `src/anatomy/subdivision.ts` | `skinCage.ts` |
| Viewport scene construction | `src/scene/viewportSceneSetup.ts` | `viewportFrameStep.ts` |
| Per-frame viewport update | `src/scene/viewportFrameStep.ts` | `viewportSceneSetup.ts` |
| Camera navigation gestures | `src/scene/blenderControls.ts` | `viewportPointerController.ts` |
| Pointer / raycast interaction (paint, poke, handle drag) | `src/scene/viewportPointerController.ts` | `blenderControls.ts` |
| Handle meshes and gizmos | `src/scene/viewportHandles.ts`, `src/scene/viewportGizmos.ts` | `viewportSceneSetup.ts` |
| Layer visibility sync | `src/scene/viewportLayerSync.ts` | `viewportHandles.ts` |
| Public scene export added | `src/scene/index.ts` | implementation files |

## Legacy files

`legacyFatSolver.ts`, `legacySoftBody.ts`, `legacyWebGpuSoftBody.ts`,
`legacyWebGpuSoftBodyShader.ts` are kept only for reference. Do not edit them to
change current behavior; edit the current file named in the table above.

## Anything not listed

If your task is not in the table, read `src/anatomy/index.ts` to find the
owning module, then read that module's banner before editing.

## Body-weight fence

Changes that alter body mass must pass `npm test`. The fixture is
`tests/fixtures/body-weight-reference.json`. Do not raise the tolerance; see
`AGENTS.md`.
