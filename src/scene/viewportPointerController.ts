/*
 * Purpose: Attaches pointer/raycast interaction (paint, poke, handle drag) to the viewport.
 * Inputs: AnatomyViewportSceneRuntime plus AttachViewportPointerOptions callbacks.
 * Outputs: DOM listener wiring and interaction state (poke, brush gizmo, surface hit).
 * To change camera navigation gestures, edit blenderControls.ts; not this file.
 */
import * as THREE from 'three';
import type { ActivePokeInput } from '../anatomy/softBody';
import type { Vec3, WheelTarget } from '../anatomy/types';
import { pickClosestSkinVertexAtClientPos } from '../components/viewportInspectHelpers';
import { paintVoxelsAtHit, setInteractivePoke } from '../components/viewportInteractionHelpers';
import type { AnatomyViewportSceneRuntime, HandleMeta } from '../components/viewportRuntimeTypes';
import type { Viewport3DProps } from '../components/viewportTypes';

export interface AttachViewportPointerOptions {
  getProps: () => Viewport3DProps;
  getRuntime: () => AnatomyViewportSceneRuntime | null;
  getInteractivePoke: () => ActivePokeInput | null;
  setInteractivePokeValue: (val: ActivePokeInput | null) => void;
  setLastSurfaceHit: (hit: { point: Vec3; normal: Vec3 } | null) => void;
  updateBrushGizmo: (hit: { point: Vec3; normal: Vec3 } | null) => void;
  requestRender: () => void;
}

export function attachViewportPointerController(
  runtime: AnatomyViewportSceneRuntime,
  options: AttachViewportPointerOptions,
): () => void {
  const {
    getProps,
    getRuntime,
    getInteractivePoke,
    setInteractivePokeValue,
    setLastSurfaceHit,
    updateBrushGizmo,
    requestRender,
  } = options;
  const { renderer, camera, controls } = runtime;
  const raycaster = new THREE.Raycaster();
  const pointerNdc = new THREE.Vector2();
  const dragPlane = new THREE.Plane();
  const dragIntersect = new THREE.Vector3();
  const camDir = new THREE.Vector3();
  const lastPaintStatsTimeRef = { current: 0 };

  const propsRefShim = {
    get current() {
      return getProps();
    },
  };
  const runtimeRefShim = {
    get current() {
      return getRuntime();
    },
  };
  const pokeRefShim = {
    get current() {
      return getInteractivePoke();
    },
    set current(val: ActivePokeInput | null) {
      setInteractivePokeValue(val);
    },
  };

  let activeDragHandle: HandleMeta | null = null;
  let isPainting = false;

  const updateNdc = (e: PointerEvent | WheelEvent) => {
    const rect = renderer.domElement.getBoundingClientRect();
    pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  };

  const raycastSkinSurface = (): { point: Vec3; normal: Vec3 } | null => {
    const sr = getRuntime();
    if (!sr || !sr.skinMesh) return null;
    raycaster.setFromCamera(pointerNdc, camera);
    const hits = raycaster.intersectObject(sr.skinMesh, false);
    if (hits.length === 0) return null;
    const h = hits[0];
    const worldNormal = h.face
      ? h.face.normal.clone().transformDirection(h.object.matrixWorld).normalize()
      : new THREE.Vector3(0, 0, 1);

    if (sr.characterRoot) {
      const localPoint = sr.characterRoot.worldToLocal(h.point.clone());
      const localNormal = worldNormal
        .clone()
        .applyQuaternion(sr.characterRoot.quaternion.clone().invert())
        .normalize();
      return {
        point: [localPoint.x, localPoint.y, localPoint.z],
        normal: [localNormal.x, localNormal.y, localNormal.z],
      };
    }

    return {
      point: [h.point.x, h.point.y, h.point.z],
      normal: [worldNormal.x, worldNormal.y, worldNormal.z],
    };
  };

  const paintAtHit = (hit: { point: Vec3; normal: Vec3 }) => {
    paintVoxelsAtHit({
      propsRef: propsRefShim,
      sceneRefs: runtimeRefShim,
      hit,
      requestRender,
      lastPaintStatsTimeRef,
    });
  };

  const updateInteractivePoke = (hit: { point: Vec3; normal: Vec3 }, force: number) => {
    setInteractivePoke(hit, force, pokeRefShim, runtimeRefShim, requestRender);
  };

  controls.onTouchTap = (clientX, clientY) => {
    const p = getProps();
    const sr = getRuntime();
    if (!sr || p.mode !== 'inspect' || !p.onInspectVertex) return;
    const vIdx = pickClosestSkinVertexAtClientPos(
      clientX,
      clientY,
      renderer.domElement,
      camera,
      sr.skinMesh,
      sr.skinPosBuffer,
      raycaster,
      sr.characterRoot,
    );
    if (vIdx !== null) p.onInspectVertex(vIdx);
  };

  const onPointerDown = (e: PointerEvent) => {
    if (e.pointerType === 'touch') return;
    if (e.button !== 0 || controls.isNavigating()) return;
    if (e.getModifierState && e.getModifierState('Space')) return;

    updateNdc(e);
    const sr = getRuntime();
    if (!sr) return;
    const p = getProps();

    if (p.mode === 'inspect') {
      const vIdx = pickClosestSkinVertexAtClientPos(
        e.clientX,
        e.clientY,
        renderer.domElement,
        camera,
        sr.skinMesh,
        sr.skinPosBuffer,
        raycaster,
        sr.characterRoot,
      );
      if (vIdx !== null && p.onInspectVertex) p.onInspectVertex(vIdx);
      return;
    }

    if (p.mode === 'preview' || p.mode === 'swing' || p.mode === 'poseCheck') {
      const hit = raycastSkinSurface();
      if (hit) {
        updateInteractivePoke(hit, p.poke.force);
        renderer.domElement.style.cursor = 'pointer';
        try {
          renderer.domElement.setPointerCapture(e.pointerId);
        } catch {
          // ignore
        }
      }
      return;
    }

    if (p.mode === 'paint') {
      const hit = raycastSkinSurface();
      if (hit) {
        isPainting = true;
        setLastSurfaceHit(hit);
        updateBrushGizmo(hit);
        paintAtHit(hit);
        try {
          renderer.domElement.setPointerCapture(e.pointerId);
        } catch {
          // ignore
        }
      }
      return;
    }

    if (p.mode === 'muscle' || p.mode === 'skin') {
      raycaster.setFromCamera(pointerNdc, camera);
      const handleHits = raycaster.intersectObjects(sr.handleMeshes, false);
      if (handleHits.length > 0) {
        const hitObj = handleHits[0].object as THREE.Mesh;
        const meta = hitObj.userData as HandleMeta;
        activeDragHandle = meta;
        p.onSelectNode({
          kind: meta.kind,
          ownerId: meta.ownerId,
          stationIndex: meta.stationIndex,
          nodeIndex: meta.nodeIndex,
        });
        if (meta.kind === 'muscle') p.onSelectMuscle(meta.ownerId);

        camera.getWorldDirection(camDir);
        dragPlane.setFromNormalAndCoplanarPoint(camDir.negate(), handleHits[0].point);
        renderer.domElement.style.cursor = 'grabbing';
        try {
          renderer.domElement.setPointerCapture(e.pointerId);
        } catch {
          // ignore
        }
        return;
      }

      if (p.mode === 'muscle') {
        const muscleTargets = Array.from(sr.muscleMeshes.values()).map((m) => m.mesh);
        const mHits = raycaster.intersectObjects(muscleTargets, false);
        if (mHits.length > 0) {
          const mId = mHits[0].object.userData.muscleId as string;
          if (mId) {
            p.onSelectMuscle(mId);
            p.onSelectNode(null);
          }
        }
      }
    }
  };

  const onPointerMove = (e: PointerEvent) => {
    if (e.pointerType === 'touch' || controls.isNavigating()) return;
    updateNdc(e);
    const sr = getRuntime();
    if (!sr) return;
    const p = getProps();

    if (
      getInteractivePoke()?.active &&
      (p.mode === 'preview' || p.mode === 'swing' || p.mode === 'poseCheck')
    ) {
      const hit = raycastSkinSurface();
      if (hit) updateInteractivePoke(hit, p.poke.force);
      renderer.domElement.style.cursor = 'pointer';
      return;
    }

    if (activeDragHandle) {
      raycaster.setFromCamera(pointerNdc, camera);
      if (raycaster.ray.intersectPlane(dragPlane, dragIntersect)) {
        const pt = sr.characterRoot
          ? sr.characterRoot.worldToLocal(dragIntersect.clone())
          : dragIntersect;
        const worldPos: Vec3 = [pt.x, pt.y, pt.z];
        if (activeDragHandle.kind === 'muscle') {
          p.onMuscleNodeDrag(
            activeDragHandle.ownerId,
            activeDragHandle.stationIndex,
            activeDragHandle.nodeIndex,
            worldPos,
          );
        } else {
          p.onSkinNodeDrag(
            activeDragHandle.ownerId,
            activeDragHandle.stationIndex,
            activeDragHandle.nodeIndex,
            worldPos,
          );
        }
      }
      return;
    }

    if (p.mode === 'paint') {
      const hit = raycastSkinSurface();
      setLastSurfaceHit(hit);
      updateBrushGizmo(hit);
      requestRender();
      if (isPainting && hit) paintAtHit(hit);
      renderer.domElement.style.cursor = hit ? 'crosshair' : 'default';
      return;
    }

    if (p.mode === 'muscle' || p.mode === 'skin') {
      raycaster.setFromCamera(pointerNdc, camera);
      const handleHits = raycaster.intersectObjects(sr.handleMeshes, false);
      renderer.domElement.style.cursor = handleHits.length > 0 ? 'grab' : 'default';
    } else {
      renderer.domElement.style.cursor = 'default';
    }
  };

  const onPointerUp = (e: PointerEvent) => {
    if (e.pointerType === 'touch') return;
    if (getInteractivePoke()) {
      setInteractivePokeValue(null);
      renderer.domElement.style.cursor = 'default';
      requestRender();
    }
    if (activeDragHandle) {
      activeDragHandle = null;
      renderer.domElement.style.cursor = 'default';
      getProps().onDragEnd();
    }
    if (isPainting) {
      isPainting = false;
      getProps().onBrushPainted();
    }
    try {
      renderer.domElement.releasePointerCapture(e.pointerId);
    } catch {
      // ignore
    }
  };

  const onWheel = (e: WheelEvent) => {
    const p = getProps();
    if (p.mode !== 'paint') return;
    e.preventDefault();
    e.stopPropagation();

    const sign = Math.sign(e.deltaY);
    if (sign === 0) return;

    let target: WheelTarget = p.wheelTarget;
    if (e.shiftKey) target = 'radius';
    else if (e.altKey) target = 'falloff';
    else if (e.ctrlKey) target = 'stiffness';

    p.onWheelAdjust(target, -sign);
  };

  renderer.domElement.addEventListener('pointerdown', onPointerDown);
  window.addEventListener('pointermove', onPointerMove);
  window.addEventListener('pointerup', onPointerUp);
  renderer.domElement.addEventListener('wheel', onWheel, { passive: false });

  return () => {
    window.removeEventListener('pointermove', onPointerMove);
    window.removeEventListener('pointerup', onPointerUp);
    renderer.domElement.removeEventListener('pointerdown', onPointerDown);
    renderer.domElement.removeEventListener('wheel', onWheel);
  };
}
