import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from 'react';
import {
  buildAnatomySnapshot,
  buildProportionalAnatomy,
  buildUnifiedHumanSkinMesh,
  DEFAULT_FAT_PHYSICS,
  DEFAULT_LEGACY_FAT_PHYSICS,
  type BrushSettings,
  type EditMode,
  type FasciaMeshData,
  type FatPhysicsSettings,
  type FatSolverMode,
  type FatVoxel,
  type LayerVisibility,
  type MuscleDef,
  type PokeSettings,
  type RunSettings,
  type SkeletonBone,
  type SkeletonJoint,
  type SkinBranch,
  type UnifiedSkinBuildOptions,
  type UnifiedSkinMeshData,
  type VoxelStats,
} from './anatomy';
import { Viewport3D, type Viewport3DHandle } from './components/Viewport3D';

type ViewMode = 'skin' | 'cage' | 'muscles' | 'skeleton' | 'combined';
type MeshQuality = 'standard' | 'dense';

interface SideSettings extends FatPhysicsSettings {
  solver: FatSolverMode;
  bulge: number;
  playing: boolean;
  speed: number;
  jiggleScale: number;
  quality: MeshQuality;
  smoothing: number;
  muscleRelief: boolean;
  bump: number;
  greySkin: boolean;
  wireframe: boolean;
  view: ViewMode;
}

interface ComparisonModel {
  joints: SkeletonJoint[];
  bones: SkeletonBone[];
  muscles: MuscleDef[];
  skin: SkinBranch[];
  voxels: FatVoxel[];
  voxelStats: VoxelStats;
  fascia: FasciaMeshData;
  initialSkinMesh: UnifiedSkinMeshData;
}

const noop = () => {};
const CAMERA_START_DEGREES = 24;
const CAMERA_ROTATION_DEGREES_PER_SECOND = 5;

function makeInitialSettings(solver: FatSolverMode): SideSettings {
  return {
    solver,
    bulge: solver === 'legacy' ? 0 : DEFAULT_LEGACY_FAT_PHYSICS.bulge,
    playing: true,
    speed: 1,
    jiggleScale: 1.05,
    softness: DEFAULT_FAT_PHYSICS.softness,
    damping: DEFAULT_FAT_PHYSICS.damping,
    coupling: DEFAULT_FAT_PHYSICS.coupling,
    fasciaStiffness: DEFAULT_FAT_PHYSICS.fasciaStiffness,
    quality: 'standard',
    smoothing: 10,
    muscleRelief: true,
    bump: 0.0004,
    greySkin: false,
    wireframe: false,
    view: 'skin',
  };
}

function makeBuildOptions(settings: SideSettings): UnifiedSkinBuildOptions {
  const dense = settings.quality === 'dense';
  return {
    resolution: dense ? [136, 184, 84] as const : [104, 144, 66] as const,
    skinSamplesPerBranch: dense ? 80 : 64,
    muscleSamplesPerBranch: dense ? 20 : 16,
    smoothingIterations: settings.smoothing,
    includeMuscleRelief: settings.muscleRelief,
  };
}

function geometryKey(settings: SideSettings): string {
  return [
    settings.quality,
    settings.smoothing,
    settings.muscleRelief ? 'relief' : 'no-relief',
  ].join('|');
}

function buildSideMesh(model: ComparisonModel, settings: SideSettings): UnifiedSkinMeshData {
  return buildUnifiedHumanSkinMesh(
    model.skin,
    model.muscles,
    model.joints,
    model.bones,
    model.voxels,
    makeBuildOptions(settings),
  );
}

interface ComparisonSideProps {
  side: 'A' | 'B';
  title: string;
  description: string;
  initialSolver: FatSolverMode;
  model: ComparisonModel;
  viewportRef: RefObject<Viewport3DHandle | null>;
}

function ComparisonSide({
  side,
  title,
  description,
  initialSolver,
  model,
  viewportRef,
}: ComparisonSideProps) {
  const [settings, setSettings] = useState<SideSettings>(() => makeInitialSettings(initialSolver));
  const [mesh, setMesh] = useState<UnifiedSkinMeshData>(() => model.initialSkinMesh);
  const [builtGeometryKey, setBuiltGeometryKey] = useState(() =>
    geometryKey(makeInitialSettings(initialSolver)),
  );
  const [status, setStatus] = useState('Ready');
  const stiffnessMemoryRef = useRef<Map<string, number>>(new Map());

  const update = <K extends keyof SideSettings>(key: K, value: SideSettings[K]) => {
    setSettings((current) => ({ ...current, [key]: value }));
  };

  const layers = useMemo<LayerVisibility>(() => ({
    skin: settings.view === 'skin' || settings.view === 'cage' || settings.view === 'combined',
    muscles: settings.view === 'muscles' || settings.view === 'combined',
    fascia: settings.view === 'combined',
    skeleton: settings.view === 'skeleton' || settings.view === 'combined',
    fat: false,
    showAllLattices: false,
  }), [settings.view]);

  const runSettings = useMemo<RunSettings>(() => ({
    playing: settings.playing,
    speed: settings.speed,
    jiggleScale: settings.jiggleScale,
  }), [settings.playing, settings.speed, settings.jiggleScale]);

  const fatPhysics = useMemo<FatPhysicsSettings>(() => ({
    softness: settings.softness,
    damping: settings.damping,
    coupling: settings.coupling,
    fasciaStiffness: settings.fasciaStiffness,
  }), [settings.softness, settings.damping, settings.coupling, settings.fasciaStiffness]);

  const poke = useMemo<PokeSettings>(() => ({ preset: 'none', force: 0.058 }), []);
  const brush = useMemo<BrushSettings>(() => ({
    depthMeters: 0.016,
    radiusMeters: 0.065,
    falloff: 0.6,
    targetStiffness: 0.9,
    strength: 0.85,
    polarity: 'paint',
    mirrorX: false,
  }), []);

  const rebuild = () => {
    setStatus('Rebuilding mesh…');
    try {
      const nextMesh = buildSideMesh(model, settings);
      setMesh(nextMesh);
      setBuiltGeometryKey(geometryKey(settings));
      setStatus('Mesh updated');
    } catch (error) {
      console.error('Could not rebuild comparison mesh.', error);
      setStatus('Rebuild failed — see console');
    }
  };

  const capture = () => {
    const image = viewportRef.current?.captureScreenshot?.();
    if (!image) {
      setStatus('Screenshot capture failed');
      return;
    }
    const link = document.createElement('a');
    link.href = image;
    link.download = 'tissue-comparison-' + side.toLowerCase() + '-' + Date.now() + '.png';
    link.click();
    setStatus('Screenshot saved');
  };

  const desiredGeometryKey = geometryKey(settings);
  const geometryDirty = desiredGeometryKey !== builtGeometryKey;
  const mode: EditMode = settings.view === 'cage' ? 'skin' : 'preview';
  const skinOpacity = settings.view === 'combined' ? 0.42 : 1;

  return (
    <section className="compare-panel">
      <header className="compare-panel-heading">
        <div>
          <div className="compare-eyebrow">SIDE {side}</div>
          <h2>{title}</h2>
          <p>{description}</p>
        </div>
        <div className="compare-solver-badge">{settings.solver.toUpperCase()}</div>
      </header>

      <div className="compare-viewport">
        <Viewport3D
          ref={viewportRef}
          mode={mode}
          joints={model.joints}
          bones={model.bones}
          muscles={model.muscles}
          skinBranches={model.skin}
          unifiedSkin={mesh}
          unifiedFascia={model.fascia}
          voxels={model.voxels}
          voxelPitch={0.02}
          bodyFat={0.10}
          layers={layers}
          skinOpacity={skinOpacity}
          greySkin={settings.greySkin}
          skinBumpScale={settings.bump}
          captureEnabled
          skinWireframe={settings.wireframe}
          runSettings={runSettings}
          fatPhysics={fatPhysics}
          fatSolver={settings.solver}
          legacyBulge={settings.bulge}
          poke={poke}
          selectedMuscleId="pec_L"
          selection={null}
          mirrorX={false}
          brush={brush}
          wheelTarget="depth"
          stiffnessMemoryRef={stiffnessMemoryRef}
          onSelectMuscle={noop}
          onSelectNode={noop}
          onMuscleNodeDrag={noop}
          onSkinNodeDrag={noop}
          onDragEnd={noop}
          onBrushPainted={noop}
          onWheelAdjust={noop}
        />
      </div>

      <div className="compare-settings">
        <div className="compare-section-title">DISPLAY</div>
        <label className="compare-field">
          <span>View</span>
          <select value={settings.view} onChange={(event) => update('view', event.target.value as ViewMode)}>
            <option value="skin">Skin surface</option>
            <option value="cage">Skin cage</option>
            <option value="muscles">Muscles</option>
            <option value="skeleton">Skeleton</option>
            <option value="combined">Combined</option>
          </select>
        </label>
        <label className="compare-field">
          <span>Solver</span>
          <select value={settings.solver} onChange={(event) => update('solver', event.target.value as FatSolverMode)}>
            <option value="xpbd">XPBD</option>
            <option value="legacy">Legacy</option>
          </select>
        </label>
        <label className="compare-check">
          <input type="checkbox" checked={settings.playing} onChange={(event) => update('playing', event.target.checked)} />
          <span>Run simulation</span>
        </label>

        <div className="compare-section-title">SIMULATION</div>
        <label className="compare-field">
          <span>Jiggle strength <output>{settings.jiggleScale.toFixed(2)}</output></span>
          <input type="range" min="0" max="2" step="0.05" value={settings.jiggleScale} onChange={(event) => update('jiggleScale', Number(event.target.value))} />
        </label>
        <label className="compare-field">
          <span>Run speed <output>{settings.speed.toFixed(2)}×</output></span>
          <input type="range" min="0.1" max="2" step="0.05" value={settings.speed} onChange={(event) => update('speed', Number(event.target.value))} />
        </label>
        <label className="compare-field">
          <span>Softness <output>{settings.softness.toFixed(2)}</output></span>
          <input type="range" min="0" max="3" step="0.05" value={settings.softness} onChange={(event) => update('softness', Number(event.target.value))} />
        </label>
        <label className="compare-field">
          <span>Damping <output>{settings.damping.toFixed(2)}</output></span>
          <input type="range" min="0.05" max="1.6" step="0.05" value={settings.damping} onChange={(event) => update('damping', Number(event.target.value))} />
        </label>
        {settings.solver !== 'legacy' && (
          <label className="compare-field">
            <span>Neighbor coupling <output>{settings.coupling.toFixed(2)}</output></span>
            <input type="range" min="0" max="1" step="0.05" value={settings.coupling} onChange={(event) => update('coupling', Number(event.target.value))} />
          </label>
        )}
        {settings.solver === 'legacy' && (
          <label className="compare-field">
            <span>Legacy bulge <output>{settings.bulge.toFixed(2)}</output></span>
            <input type="range" min="0" max="1" step="0.05" value={settings.bulge} onChange={(event) => update('bulge', Number(event.target.value))} />
          </label>
        )}

        <div className="compare-section-title">SKIN GEOMETRY</div>
        <label className="compare-field">
          <span>Mesh resolution</span>
          <select value={settings.quality} onChange={(event) => update('quality', event.target.value as MeshQuality)}>
            <option value="standard">Standard · 104 × 144 × 66</option>
            <option value="dense">Dense · 136 × 184 × 84</option>
          </select>
        </label>
        <label className="compare-field">
          <span>Smoothing passes <output>{settings.smoothing}</output></span>
          <input type="range" min="0" max="16" step="1" value={settings.smoothing} onChange={(event) => update('smoothing', Number(event.target.value))} />
        </label>
        <label className="compare-check">
          <input type="checkbox" checked={settings.muscleRelief} onChange={(event) => update('muscleRelief', event.target.checked)} />
          <span>Muscle relief in skin SDF</span>
        </label>
        <label className="compare-field">
          <span>Skin bump <output>{settings.bump.toFixed(4)}</output></span>
          <input type="range" min="0" max="0.004" step="0.0001" value={settings.bump} onChange={(event) => update('bump', Number(event.target.value))} />
        </label>
        <label className="compare-check">
          <input type="checkbox" checked={settings.greySkin} onChange={(event) => update('greySkin', event.target.checked)} />
          <span>Grey skin</span>
        </label>
        <label className="compare-check">
          <input type="checkbox" checked={settings.wireframe} onChange={(event) => update('wireframe', event.target.checked)} />
          <span>Wireframe</span>
        </label>

        <div className="compare-actions">
          <button className="compare-primary-button" onClick={rebuild}>
            {geometryDirty ? 'Apply geometry settings' : 'Rebuild mesh'}
          </button>
          <button className="compare-secondary-button" onClick={capture}>Save view</button>
          <span className={geometryDirty ? 'compare-status is-dirty' : 'compare-status'}>
            {geometryDirty ? 'Geometry changes pending' : status}
          </span>
        </div>
        <div className="compare-mesh-stats">
          {(mesh.restPositions.length / 3).toLocaleString()} vertices
          <span>·</span>
          {(mesh.indices.length / 3).toLocaleString()} triangles
          <span>·</span>
          {model.voxels.length.toLocaleString()} fat voxels
          <span>·</span>
          voxel build {model.voxelStats.buildMs.toFixed(0)} ms
        </div>
      </div>
    </section>
  );
}

export default function ComparisonTestApp() {
  const leftViewportRef = useRef<Viewport3DHandle | null>(null);
  const rightViewportRef = useRef<Viewport3DHandle | null>(null);
  const [autoRotate, setAutoRotate] = useState(true);
  const [cameraAngle, setCameraAngle] = useState(CAMERA_START_DEGREES);
  const cameraAngleRef = useRef(CAMERA_START_DEGREES);

  const model = useMemo<ComparisonModel>(() => {
    const prop = buildProportionalAnatomy(0.10, 0.10, 1.0);
    const snap = buildAnatomySnapshot({
      skinBranches: prop.skinBranches,
      muscles: prop.muscles,
      joints: prop.joints,
      bones: prop.bones,
      bodyFat: 0.10,
      muscleMass: 0.10,
      voxelPitch: 0.02,
      stiffnessMemory: new Map(),
      skinOptions: makeBuildOptions(makeInitialSettings('xpbd')),
    });
    return {
      joints: prop.joints,
      bones: prop.bones,
      muscles: prop.muscles,
      skin: prop.skinBranches,
      voxels: snap.voxels,
      voxelStats: snap.voxelStats,
      fascia: snap.unifiedFascia,
      initialSkinMesh: snap.unifiedSkin,
    };
  }, []);

  const applyCameraAngle = useCallback((degrees: number) => {
    leftViewportRef.current?.setCameraAzimuth?.(degrees);
    rightViewportRef.current?.setCameraAzimuth?.(degrees);
  }, []);

  useEffect(() => {
    applyCameraAngle(CAMERA_START_DEGREES);
  }, [applyCameraAngle]);

  useEffect(() => {
    if (!autoRotate) return;
    let animationFrame = 0;
    let previousTime = 0;
    let lastUiUpdate = 0;

    const animate = (time: number) => {
      if (previousTime > 0) {
        const deltaSeconds = Math.min((time - previousTime) / 1000, 0.1);
        const nextAngle = (cameraAngleRef.current + deltaSeconds * CAMERA_ROTATION_DEGREES_PER_SECOND) % 360;
        cameraAngleRef.current = nextAngle;
        applyCameraAngle(nextAngle);
        if (time - lastUiUpdate >= 100) {
          setCameraAngle(nextAngle);
          lastUiUpdate = time;
        }
      }
      previousTime = time;
      animationFrame = window.requestAnimationFrame(animate);
    };

    animationFrame = window.requestAnimationFrame(animate);
    return () => window.cancelAnimationFrame(animationFrame);
  }, [autoRotate, applyCameraAngle]);

  const handleManualCameraAngle = (value: number) => {
    setAutoRotate(false);
    cameraAngleRef.current = value;
    setCameraAngle(value);
    applyCameraAngle(value);
  };

  return (
    <main className="compare-shell">
      <header className="compare-topbar">
        <div className="compare-page-title">
          <div className="compare-eyebrow">TISSUE SIM · DIAGNOSTICS</div>
          <h1>Side-by-side comparison</h1>
          <p>Same anatomy, independent solver and surface settings.</p>
        </div>
        <div className="compare-camera-panel">
          <div className="compare-camera-mode">
            <span>CAMERA</span>
            <button className={autoRotate ? 'is-selected' : ''} onClick={() => setAutoRotate(true)}>Auto rotate</button>
            <button className={!autoRotate ? 'is-selected' : ''} onClick={() => setAutoRotate(false)}>Manual</button>
          </div>
          <label className="compare-camera-slider">
            <span>Azimuth <output>{cameraAngle.toFixed(1)}°</output></span>
            <input
              type="range"
              min="0"
              max="360"
              step="0.1"
              value={cameraAngle}
              onChange={(event) => handleManualCameraAngle(Number(event.target.value))}
              aria-label="Shared camera rotation angle"
            />
          </label>
          <div className="compare-camera-hint">
            {autoRotate ? 'Slow orbit · 5° per second' : 'Drag the slider to rotate both views'}
          </div>
        </div>
      </header>

      <div className="compare-panels">
        <ComparisonSide
          side="A"
          title="Baseline"
          description="Reference solver and surface settings"
          initialSolver="xpbd"
          model={model}
          viewportRef={leftViewportRef}
        />
        <ComparisonSide
          side="B"
          title="Variant"
          description="Independent settings · Legacy starts with bulge disabled"
          initialSolver="legacy"
          model={model}
          viewportRef={rightViewportRef}
        />
      </div>
      <footer className="compare-footer">
        Camera rotation is synchronized. Each side keeps its own simulation state, solver, and mesh build settings.
      </footer>
    </main>
  );
}
