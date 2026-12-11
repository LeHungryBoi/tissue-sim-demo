import { forwardRef, useImperativeHandle, useRef, useState } from 'react';
import {
  resetFatSimBuffers,
  resetMuscleSimBuffers,
  type ActivePokeInput,
  type Vec3,
} from '../anatomy';
import { updateBrushGizmoForRuntime } from '../scene';
import { useViewportSceneMount } from './useViewportSceneMount';
import { useViewportSyncEffects } from './useViewportSyncEffects';
import type { AnatomyViewportSceneRuntime } from './viewportRuntimeTypes';
import type { Viewport3DProps, ViewportHandle } from './viewportTypes';

export type { Viewport3DProps, ViewportHandle as Viewport3DHandle } from './viewportTypes';

export const Viewport3D = forwardRef<ViewportHandle, Viewport3DProps>(function Viewport3D(
  props,
  ref,
) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [contextLost, setContextLost] = useState(false);

  const propsRef = useRef(props);
  propsRef.current = props;

  const sceneRefs = useRef<AnatomyViewportSceneRuntime | null>(null);
  const lastSurfaceHitRef = useRef<{ point: Vec3; normal: Vec3 } | null>(null);
  const interactivePokeRef = useRef<ActivePokeInput | null>(null);

  useImperativeHandle(ref, () => ({
    setCameraPreset: (preset) => {
      sceneRefs.current?.controls.setPreset(preset);
    },
    setCameraAzimuth: (degrees) => {
      sceneRefs.current?.controls.setAzimuth?.((degrees * Math.PI) / 180);
    },
    setCameraView: (opts) => {
      const c = sceneRefs.current?.controls;
      if (!c?.setView) return;
      const target: Vec3 = opts.target ?? [c.target.x, c.target.y, c.target.z];
      const radius = opts.radius ?? 2.2;
      const phi = ((opts.polarDeg ?? 84) * Math.PI) / 180;
      const theta = ((opts.azimuthDeg ?? 0) * Math.PI) / 180;
      c.setView(target, radius, phi, theta);
    },
    stepZoom: (dir) => {
      sceneRefs.current?.controls.stepZoom(dir);
    },
    setRunPhase: (phase) => {
      const sr = sceneRefs.current;
      if (!sr) return;
      sr.runPhase = phase;
      sr.pokePhase = phase;
      resetFatSimBuffers(sr.simBuffers);
      resetMuscleSimBuffers(sr.muscleSimBuffers);
      sr.lastPoseCheckKey = '';
      sr.poseCheckSettleFrames = 10;
      sr.tissueSettling = true;
      sr.requestRender();
    },
    settleStaticPose: () => {
      const sr = sceneRefs.current;
      if (!sr) return;
      sr.lastPoseCheckKey = '';
      sr.poseCheckSettleFrames = 18;
      sr.tissueSettling = true;
      sr.requestRender();
    },
    captureScreenshot: () => {
      const sr = sceneRefs.current;
      if (!sr) return null;
      sr.renderer.render(sr.scene, sr.camera);
      try {
        return sr.renderer.domElement.toDataURL('image/png');
      } catch (error) {
        console.error('Could not capture visual-test screenshot.', error);
        return null;
      }
    },
  }));

  const updateBrushGizmo = (hit: { point: Vec3; normal: Vec3 } | null) => {
    const sr = sceneRefs.current;
    if (!sr) return;
    updateBrushGizmoForRuntime(sr, propsRef.current.mode, propsRef.current.brush, hit);
  };

  useViewportSceneMount({
    variant: 'editor',
    mountRef,
    setContextLost,
    propsRef,
    sceneRefs,
    lastSurfaceHitRef,
    interactivePokeRef,
    updateBrushGizmo,
  });

  useViewportSyncEffects(props, propsRef, sceneRefs, lastSurfaceHitRef, updateBrushGizmo);

  return (
    <div className="relative w-full h-full">
      <div
        ref={mountRef}
        data-testid="viewport-canvas-host"
        className="w-full h-full"
      />
      {contextLost && (
        <div className="absolute inset-0 flex items-center justify-center bg-[#14171d] text-slate-200">
          <div className="text-center space-y-2">
            <p className="font-display text-lg font-semibold">WebGL Context Suspended</p>
            <p className="text-sm text-slate-400">
              Waiting for graphics context restoration.
            </p>
          </div>
        </div>
      )}
    </div>
  );
});
