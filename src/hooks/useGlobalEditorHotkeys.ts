import { useEffect } from 'react';
import type { Dispatch, MutableRefObject, SetStateAction } from 'react';
import type { EditMode, RunSettings, WheelTarget } from '../anatomy';
import type { ViewportHandle } from '../components/viewportTypes';

interface GlobalEditorHotkeysOptions {
  mode: EditMode;
  handleChangeMode: (mode: EditMode) => void;
  handleWheelAdjust: (target: WheelTarget, deltaSign: number) => void;
  setRunSettings: Dispatch<SetStateAction<RunSettings>>;
  setDockCollapsed: Dispatch<SetStateAction<boolean>>;
  setMirrorX: Dispatch<SetStateAction<boolean>>;
  setWheelTarget: Dispatch<SetStateAction<WheelTarget>>;
  viewportRef: MutableRefObject<ViewportHandle | null>;
}

export function useGlobalEditorHotkeys({
  mode, handleChangeMode, handleWheelAdjust, setRunSettings,
  setDockCollapsed, setMirrorX, setWheelTarget, viewportRef,
}: GlobalEditorHotkeysOptions): void {
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      const key = e.key.toLowerCase();
      if (e.key === 'Tab') {
        e.preventDefault();
        const order: EditMode[] = ['preview', 'swing', 'poseCheck', 'armature', 'muscle', 'skin', 'paint', 'inspect'];
        handleChangeMode(order[(order.indexOf(mode) + 1) % order.length]);
        return;
      }
      if (key === 'p') setRunSettings((r) => ({ ...r, playing: !r.playing }));
      else if (key === 'h') setDockCollapsed((c) => !c);
      else if (key === 'x') setMirrorX((m) => !m);
      else if (key === 'd') setWheelTarget('depth');
      else if (key === 'r') setWheelTarget('radius');
      else if (key === 'f') setWheelTarget('falloff');
      else if (key === 's') setWheelTarget('stiffness');
      else if (key === 'i') setWheelTarget('strength');
      else if (e.key === '1' || e.code === 'Numpad1') viewportRef.current?.setCameraPreset('front');
      else if (e.key === '3' || e.code === 'Numpad3') viewportRef.current?.setCameraPreset('right');
      else if (e.key === '7' || e.code === 'Numpad7') viewportRef.current?.setCameraPreset('top');
      else if (e.key === 'Home') viewportRef.current?.setCameraPreset('threeQuarter');
      else if (e.key === '[') handleWheelAdjust('radius', -1);
      else if (e.key === ']') handleWheelAdjust('radius', 1);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleChangeMode, handleWheelAdjust, mode, setDockCollapsed, setMirrorX, setRunSettings, setWheelTarget, viewportRef]);
}
