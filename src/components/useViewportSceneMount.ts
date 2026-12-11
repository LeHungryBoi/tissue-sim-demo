import { useEffect } from 'react';
import type { Dispatch, MutableRefObject, SetStateAction } from 'react';
import type { ActivePokeInput, Vec3 } from '../anatomy';
import {
  attachViewportPointerController,
  createAnatomyViewportScene,
  createFrameStepScratch,
  FrameRateTracker,
  stepAnatomyViewportFrame,
} from '../scene';
import type { AnatomyViewportSceneRuntime, ViewportVariant } from '../components/viewportRuntimeTypes';
import type { FatComputeBackend, Viewport3DProps } from '../components/viewportTypes';
import { detectSoftwareGl } from './viewportUtils';

interface UseViewportSceneMountOptions {
  variant: ViewportVariant;
  mountRef: MutableRefObject<HTMLDivElement | null>;
  setContextLost: Dispatch<SetStateAction<boolean>>;
  propsRef: MutableRefObject<Viewport3DProps>;
  sceneRefs: MutableRefObject<AnatomyViewportSceneRuntime | null>;
  lastSurfaceHitRef: MutableRefObject<{ point: Vec3; normal: Vec3 } | null>;
  interactivePokeRef: MutableRefObject<ActivePokeInput | null>;
  updateBrushGizmo: (hit: { point: Vec3; normal: Vec3 } | null) => void;
}

export function useViewportSceneMount({
  variant,
  mountRef,
  setContextLost,
  propsRef,
  sceneRefs,
  lastSurfaceHitRef,
  interactivePokeRef,
  updateBrushGizmo,
}: UseViewportSceneMountOptions): void {
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = detectSoftwareGl();
    const scratch = createFrameStepScratch();
    const fpsTracker = new FrameRateTracker({ windowMs: 500, idleTimeoutMs: 1100 });
    let lastReportedBackend: FatComputeBackend | null = null;
    const reportBackend = (next: FatComputeBackend) => {
      if (disposed || next === lastReportedBackend) return;
      lastReportedBackend = next;
      propsRef.current.onComputeBackendChange?.(next);
    };
    let frameId = 0;
    let renderBusy = false;
    let renderDirty = false;
    let disposed = false;
    let lastTime = performance.now();

    function afterDraw(cb: () => void) {
      const gl = setup.runtime.renderer.getContext() as WebGL2RenderingContext;
      if (!gl || typeof gl.fenceSync !== 'function') {
        frameId = window.setTimeout(cb, 80);
        return;
      }
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed) {
          if (sync) gl.deleteSync(sync);
          return;
        }
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 80);
        }
      };
      frameId = window.setTimeout(poll, 5);
    }

    function requestRender() {
      if (disposed) return;
      if (renderBusy) {
        renderDirty = true;
        return;
      }
      renderBusy = true;
      frameId = requestAnimationFrame(() => {
        if (disposed) return;
        void (async () => {
          const wasDirty = renderDirty;
          renderDirty = false;
          const now = performance.now();
          const dt = (now - lastTime) / 1000;
          lastTime = now;

          const stillMoving = setup.runtime.controls.update(dt);
          await stepAnatomyViewportFrame({
            sr: setup.runtime,
            getProps: () => propsRef.current,
            isDisposed: () => disposed,
            interactivePoke: interactivePokeRef.current,
            dt,
            isSoftwareGl,
            scratch,
          });
          if (disposed) {
            renderBusy = false;
            return;
          }
          setup.runtime.renderer.render(setup.runtime.scene, setup.runtime.camera);

          const frameEnd = performance.now();
          fpsTracker.recordFrame(frameEnd);
          if (fpsTracker.shouldNotify(frameEnd, 400)) {
            propsRef.current.onFpsChange?.(fpsTracker.getFps(frameEnd));
            fpsTracker.markNotified(frameEnd);
          }
          if (setup.runtime.resolvedComputeBackend) {
            reportBackend(setup.runtime.resolvedComputeBackend);
          }

          const p = propsRef.current;
          const animId = p.runSettings.animationId ?? 'run';
          const isAnimMode =
            p.mode === 'preview' ||
            p.mode === 'swing' ||
            p.mode === 'armature' ||
            p.mode === 'inspect';
          const keepRunning =
            (p.runSettings.playing && animId !== 'static' && isAnimMode) ||
            ((p.mode === 'preview' || p.mode === 'swing') &&
              (p.poke.preset !== 'none' ||
                Boolean(interactivePokeRef.current?.active) ||
                Boolean(sceneRefs.current?.tissueSettling))) ||
            ((p.mode === 'poseCheck' || isAnimMode) &&
              (Boolean(interactivePokeRef.current?.active) ||
                Boolean(sceneRefs.current?.tissueSettling)));

          const done = () => {
            renderBusy = false;
            if (
              renderDirty ||
              wasDirty ||
              stillMoving ||
              setup.runtime.controls.hasActiveTransition() ||
              keepRunning
            ) {
              requestRender();
            }
          };
          if (disposed) {
            renderBusy = false;
            return;
          }
          if (isSoftwareGl) afterDraw(done);
          else done();
        })().catch((error) => {
          console.error('Tissue simulation frame failed.', error);
          renderBusy = false;
        });
      });
    }

    const setup = createAnatomyViewportScene({
      variant,
      container,
      initialProps: propsRef.current,
      isSoftwareGl,
      requestRender,
      onContextLost: () => setContextLost(true),
      onContextRestored: () => setContextLost(false),
    });
    sceneRefs.current = setup.runtime;
    reportBackend('checking');
    void setup.runtime.gpuPipeline.then((pipe) => {
      if (!setup.runtime.resolvedComputeBackend) {
        reportBackend(pipe ? 'webgpu' : 'cpu');
      }
    });

    const idleTimer = window.setInterval(() => {
      if (disposed) return;
      const now = performance.now();
      if (fpsTracker.shouldNotify(now, 400)) {
        propsRef.current.onFpsChange?.(fpsTracker.getFps(now));
        fpsTracker.markNotified(now);
      }
    }, 1000);

    const detachPointer = attachViewportPointerController(setup.runtime, {
      getProps: () => propsRef.current,
      getRuntime: () => sceneRefs.current,
      getInteractivePoke: () => interactivePokeRef.current,
      setInteractivePokeValue: (val) => {
        interactivePokeRef.current = val;
      },
      setLastSurfaceHit: (hit) => {
        lastSurfaceHitRef.current = hit;
      },
      updateBrushGizmo,
      requestRender,
    });

    const onResize = () => {
      const w = container.clientWidth || window.innerWidth;
      const h = container.clientHeight || window.innerHeight;
      setup.runtime.camera.aspect = w / h;
      setup.runtime.camera.updateProjectionMatrix();
      setup.runtime.renderer.setSize(w, h);
      requestRender();
    };
    window.addEventListener('resize', onResize);

    if (!isSoftwareGl) {
      setup.runtime.renderer.compile(setup.runtime.scene, setup.runtime.camera);
    }
    requestRender();

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      clearInterval(idleTimer);
      window.removeEventListener('resize', onResize);
      detachPointer();
      setup.dispose();
      sceneRefs.current = null;
    };
  }, [variant]);
}
