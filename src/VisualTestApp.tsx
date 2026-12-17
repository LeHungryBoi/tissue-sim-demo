import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  buildAnatomySnapshot,
  buildProportionalAnatomy,
  DEFAULT_FAT_PHYSICS,
  type BrushSettings,
  type CameraPreset,
  type EditMode,
  type LayerVisibility,
  type MuscleDef,
  type PokeSettings,
  type RunSettings,
  type SkinBranch,
} from './anatomy';
import { Viewport3D, type Viewport3DHandle } from './components/Viewport3D';
import {
  ANATOMY_CAMERA_VIEWS,
  parseVisualParams,
  useVisualTestBridge,
  VISUAL_GAIT_FRAMES,
  type VisualBridgeApi,
} from './hooks/useVisualTestBridge';

export { ANATOMY_CAMERA_VIEWS, type VisualBridgeApi };

const noop = () => {};

export default function VisualTestApp() {
  const initial = useMemo(() => parseVisualParams(), []);
  const viewport = useRef<Viewport3DHandle | null>(null);
  const stiffnessMemory = useRef<Map<string, number>>(new Map());
  const [bodyFat, setBodyFat] = useState(initial.fat);
  const [fatRounding, setFatRounding] = useState(initial.fatRounding);
  const [muscleMass, setMuscleMass] = useState(initial.muscle);
  const [skeletonScale, setSkeletonScale] = useState(initial.skeletonScale);
  const [quality, setQuality] = useState(initial.quality);
  const [muscleRelief, setMuscleRelief] = useState(initial.relief);
  const [smoothing, setSmoothing] = useState(initial.smoothing);
  const [bump, setBump] = useState(initial.bump);
  const [greySkin, setGreySkin] = useState(initial.grey);
  const [wireframe, setWireframe] = useState(initial.wireframe);
  const [view, setView] = useState(initial.view);
  const [phase, setPhase] = useState(initial.phase);
  const [pose, setPose] = useState(initial.pose);
  const [opacityOverride, setOpacityOverride] = useState<number | null>(initial.opacity);
  const [showFatVoxels, setShowFatVoxels] = useState(initial.fatVoxels);
  const [fatOpacity, setFatOpacity] = useState(initial.fatOpacity);
  const [selectedMuscleId, setSelectedMuscleId] = useState('pec_L');
  const [status, setStatus] = useState('Ready');

  const buildSceneData = useCallback(
    (
      nextFat: number,
      nextMuscle: number,
      nextSkeletonScale: number,
      nextQuality: string,
      nextSmoothing: number,
      nextRelief: boolean,
      nextRounding = initial.fatRounding,
    ) => {
      const prop = buildProportionalAnatomy(nextFat, nextMuscle, nextSkeletonScale, nextRounding);
      const dense = nextQuality === 'dense';
      const snap = buildAnatomySnapshot({
        skinBranches: prop.skinBranches,
        muscles: prop.muscles,
        joints: prop.joints,
        bones: prop.bones,
        bodyFat: nextFat,
        muscleMass: nextMuscle,
        fatRounding: nextRounding,
        voxelPitch: 0.02,
        stiffnessMemory: stiffnessMemory.current,
        skinOptions: {
          resolution: dense ? [96, 138, 56] : [74, 108, 46],
          skinSamplesPerBranch: dense ? 64 : 48,
          muscleSamplesPerBranch: dense ? 14 : 10,
          smoothingIterations: nextSmoothing,
          includeMuscleRelief: nextRelief,
          fatRounding: nextRounding,
        },
      });
      return {
        nextSkeleton: { joints: prop.joints, bones: prop.bones },
        nextMuscles: prop.muscles,
        nextSkin: prop.skinBranches,
        voxels: snap.voxels,
        stats: snap.voxelStats,
        mesh: snap.unifiedSkin,
        fascia: snap.unifiedFascia,
        bodyWeight: snap.bodyWeight,
      };
    },
    [initial.fatRounding],
  );

  const initialBuilt = useMemo(
    () =>
      buildSceneData(
        initial.fat,
        initial.muscle,
        initial.skeletonScale,
        initial.quality,
        initial.smoothing,
        initial.relief,
        initial.fatRounding,
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );
  const [skeleton, setSkeleton] = useState(initialBuilt.nextSkeleton);
  const [muscles, setMuscles] = useState<MuscleDef[]>(initialBuilt.nextMuscles);
  const [skin, setSkin] = useState<SkinBranch[]>(initialBuilt.nextSkin);
  const [data, setData] = useState({
    voxels: initialBuilt.voxels,
    stats: initialBuilt.stats,
    mesh: initialBuilt.mesh,
    fascia: initialBuilt.fascia,
    bodyWeight: initialBuilt.bodyWeight,
  });

  const rebuildWith = useCallback(
    (
      fat: number,
      mus: number,
      skel: number,
      qual: string,
      smooth: number,
      rel: boolean,
      rounding = fatRounding,
    ) => {
      const built = buildSceneData(fat, mus, skel, qual, smooth, rel, rounding);
      setSkeleton(built.nextSkeleton);
      setMuscles(built.nextMuscles);
      setSkin(built.nextSkin);
      setData({
        voxels: built.voxels,
        stats: built.stats,
        mesh: built.mesh,
        fascia: built.fascia,
        bodyWeight: built.bodyWeight,
      });
      setStatus('Rebuilt');
    },
    [buildSceneData, fatRounding],
  );

  const rebuild = useCallback(() => {
    setStatus('Building…');
    rebuildWith(bodyFat, muscleMass, skeletonScale, quality, smoothing, muscleRelief, fatRounding);
    setPose(false);
  }, [bodyFat, muscleMass, skeletonScale, quality, smoothing, muscleRelief, fatRounding, rebuildWith]);

  useVisualTestBridge({
    initial,
    viewport,
    state: {
      bodyFat,
      fatRounding,
      muscleMass,
      skeletonScale,
      fatOpacity,
      view,
      pose,
      phase,
      quality,
      muscleRelief,
      smoothing,
      bump,
      muscles,
      vertices: data.mesh.restPositions.length / 3,
      triangles: data.mesh.indices.length / 3,
      voxels: data.voxels.length,
      bodyWeight: data.bodyWeight,
      status,
    },
    actions: {
      onRebuildWith: rebuildWith,
      setBodyFat,
      setFatRounding,
      setMuscleMass,
      setSkeletonScale,
      setQuality,
      setMuscleRelief,
      setSmoothing,
      setView,
      setGreySkin,
      setWireframe,
      setBump,
      setOpacityOverride,
      setShowFatVoxels,
      setFatOpacity,
      setSelectedMuscleId,
      setPhase,
      setPose,
    },
  });

  const isCageView = view === 'cage';
  const effectiveOpacity =
    opacityOverride !== null
      ? opacityOverride
      : isCageView
        ? 0.42
        : view === 'combined'
          ? 0.5
          : 1;
  const layers = useMemo<LayerVisibility>(() => ({
    skin: (view === 'skin' || isCageView || view === 'combined') && effectiveOpacity > 0.01,
    muscles: view === 'muscles' || view === 'anatomy' || view === 'fascia' || view === 'combined' || isCageView || effectiveOpacity < 0.99,
    fascia: view === 'fascia' || view === 'combined',
    skeleton: view === 'skeleton' || view === 'anatomy' || view === 'combined' || isCageView || effectiveOpacity < 0.99,
    fat: showFatVoxels,
    showAllLattices: false,
  }), [view, isCageView, effectiveOpacity, showFatVoxels]);
  const runSettings = useMemo<RunSettings>(
    () => ({ playing: pose, speed: 0, jiggleScale: 1.05, animationId: pose ? 'run' : 'static' }),
    [pose],
  );
  useEffect(() => {
    if (pose) viewport.current?.setRunPhase?.(phase);
  }, [pose, phase]);
  const poke = useMemo<PokeSettings>(() => ({ preset: 'none', force: 0.058 }), []);
  const brush = useMemo<BrushSettings>(() => ({
    depthMeters: 0.016, radiusMeters: 0.065, falloff: 0.6, targetStiffness: 0.9,
    strength: 0.85, polarity: 'paint', mirrorX: false,
  }), []);

  const capture = () => {
    const image = viewport.current?.captureScreenshot?.();
    if (!image) { setStatus('Capture failed'); return; }
    const a = document.createElement('a');
    a.href = image; a.download = 'tissue-visual-' + view + '-' + quality + '-' + Date.now() + '.png';
    a.click(); setStatus('Screenshot saved');
  };
  const mode: EditMode = isCageView ? 'skin' : 'preview';

  return <div
    data-testid="visual-test-root"
    data-view={view}
    data-body-fat={bodyFat.toFixed(2)}
    data-fat-rounding={fatRounding.toFixed(2)}
    data-muscle-mass={muscleMass.toFixed(2)}
    data-skeleton-scale={skeletonScale.toFixed(2)}
    data-fat-opacity={fatOpacity.toFixed(2)}
    data-pose={pose ? 'true' : 'false'}
    data-phase={phase.toFixed(2)}
    data-status={status}
    data-vertices={data.mesh.restPositions.length / 3}
    data-weight-kg={data.bodyWeight.totalBodyWeightKg.toFixed(1)}
    style={{display:'grid',gridTemplateColumns:'minmax(0,1fr) 320px',height:'100dvh',background:'#111722',color:'#eef2f7',font:'13px system-ui'}}
  >
    <div style={{minWidth:0,minHeight:0}}><Viewport3D
      ref={viewport} mode={mode} joints={skeleton.joints} bones={skeleton.bones} muscles={muscles} skinBranches={skin}
      unifiedSkin={data.mesh} unifiedFascia={data.fascia} voxels={data.voxels} voxelPitch={0.02} bodyFat={bodyFat} muscleMass={muscleMass}
      layers={layers} skinOpacity={effectiveOpacity} fatOpacity={fatOpacity} greySkin={greySkin} skinBumpScale={bump} skinWireframe={wireframe}
      captureEnabled runSettings={runSettings} fatPhysics={DEFAULT_FAT_PHYSICS} fatSolver="xpbd" legacyBulge={0.75} poke={poke}
      selectedMuscleId={selectedMuscleId} selection={null} mirrorX={false} brush={brush} wheelTarget="depth"
      stiffnessMemoryRef={stiffnessMemory} onSelectMuscle={setSelectedMuscleId} onSelectNode={noop}
      onMuscleNodeDrag={noop} onSkinNodeDrag={noop} onDragEnd={noop} onBrushPainted={noop} onWheelAdjust={noop}
    /></div>
    <aside style={{overflowY:'auto',padding:16,borderLeft:'1px solid #334155'}}>
      <h2 style={{fontSize:18,margin:'0 0 5px'}}>Tissue Visual Test</h2>
      <p style={{color:'#9aa9bd',fontSize:11,marginTop:0}}>Repeatable static mesh and material inspection ({muscles.length} muscles)</p>
      <h3>View</h3>
      {(['skin','cage','muscles','anatomy','fascia','skeleton','combined'] as const).map(v=><button key={v} onClick={()=>setView(v)} style={{margin:3,padding:7,background:view===v?'#315a8a':'#273244',color:'white',border:'1px solid #53657e',borderRadius:6}}>{v}</button>)}
      <h3>Camera</h3>
      {(['front','threeQuarter','right','top'] as CameraPreset[]).map(v=><button key={v} onClick={()=>viewport.current?.setCameraPreset(v)} style={{margin:3,padding:7}}>{v}</button>)}
      <button onClick={()=>viewport.current?.stepZoom(-1)}>Zoom +</button><button onClick={()=>viewport.current?.stepZoom(1)}>Zoom −</button>
      <h3>Region closeups</h3>
      <div style={{display:'flex',flexWrap:'wrap',gap:3}}>
        {Object.keys(ANATOMY_CAMERA_VIEWS).map((rk)=><button key={rk} onClick={()=>viewport.current?.setCameraView?.(ANATOMY_CAMERA_VIEWS[rk])} style={{padding:'4px 6px',fontSize:11,background:'#1f2937',color:'#dbeafe',border:'1px solid #475569',borderRadius:4}}>{rk}</button>)}
      </div>
      <p><button onClick={capture}>Download current screenshot</button></p>
      <h3>Skin diagnosis</h3>
      <label style={{display:'block'}}><input type="checkbox" checked={muscleRelief} onChange={e=>setMuscleRelief(e.target.checked)}/> Muscle relief in skin SDF</label>
      <label style={{display:'block'}}><input type="checkbox" checked={greySkin} onChange={e=>setGreySkin(e.target.checked)}/> Grey skin</label>
      <label style={{display:'block'}}><input type="checkbox" checked={wireframe} onChange={e=>setWireframe(e.target.checked)}/> Wireframe</label>
      <label style={{display:'block'}}><input type="checkbox" checked={showFatVoxels} onChange={e=>setShowFatVoxels(e.target.checked)}/> Show fat voxels</label>
      <label style={{display:'block'}}>Fat opacity: {Math.round(fatOpacity*100)}%<input type="range" min="0" max="1" step="0.02" value={fatOpacity} onChange={e=>setFatOpacity(Number(e.target.value))}/></label>
      <label style={{display:'block'}}>Bump scale: {bump.toFixed(4)}<input type="range" min="0" max="0.004" step="0.0001" value={bump} onChange={e=>setBump(Number(e.target.value))}/></label>
      <h3>Mesh</h3>
      <select value={quality} onChange={e=>setQuality(e.target.value)}><option value="standard">Standard 104×144×66</option><option value="dense">Dense 136×184×84</option></select>
      <label style={{display:'block'}}>Smoothing passes: {smoothing}<input type="range" min="0" max="16" value={smoothing} onChange={e=>setSmoothing(Number(e.target.value))}/></label>
      <label style={{display:'block'}}>Body fat: {Math.round(bodyFat*100)}%<input type="range" min="0" max="2" step="0.02" value={bodyFat} onChange={e=>setBodyFat(Number(e.target.value))}/></label>
      <label style={{display:'block'}}>Fat rounding: {Math.round(fatRounding*100)}%<input type="range" min="0" max="1" step="0.05" value={fatRounding} onChange={e=>setFatRounding(Number(e.target.value))}/></label>
      <label style={{display:'block'}}>Muscle mass: {Math.round(muscleMass*100)}%<input type="range" min="0" max="2" step="0.02" value={muscleMass} onChange={e=>setMuscleMass(Number(e.target.value))}/></label>
      <label style={{display:'block'}}>Skeleton scale: {Math.round(skeletonScale*100)}%<input type="range" min="0.75" max="1.35" step="0.02" value={skeletonScale} onChange={e=>setSkeletonScale(Number(e.target.value))}/></label>
      <button onClick={rebuild}>Rebuild anatomy</button>
      <h3>Frozen run pose</h3>
      <label style={{display:'block'}}><input type="checkbox" checked={pose} onChange={e=>setPose(e.target.checked)}/> Enable frozen run pose</label>
      <div style={{display:'flex',alignItems:'center',gap:6,margin:'4px 0'}}>
        <button onClick={()=>{const f=((Math.round((phase/(Math.PI*2))*VISUAL_GAIT_FRAMES)-1)+VISUAL_GAIT_FRAMES)%VISUAL_GAIT_FRAMES;const p=(f/VISUAL_GAIT_FRAMES)*Math.PI*2;setPhase(p);setPose(true);viewport.current?.setRunPhase?.(p);}}>◀ Frame</button>
        <span style={{fontSize:12}}>Frame {Math.round((phase/(Math.PI*2))*VISUAL_GAIT_FRAMES)%VISUAL_GAIT_FRAMES}/{VISUAL_GAIT_FRAMES}</span>
        <button onClick={()=>{const f=(Math.round((phase/(Math.PI*2))*VISUAL_GAIT_FRAMES)+1)%VISUAL_GAIT_FRAMES;const p=(f/VISUAL_GAIT_FRAMES)*Math.PI*2;setPhase(p);setPose(true);viewport.current?.setRunPhase?.(p);}}>Frame ▶</button>
      </div>
      <label>Phase: {phase.toFixed(2)} rad<input type="range" min="0" max="6.283" step="0.01" value={phase} onChange={e=>{const p=Number(e.target.value);setPhase(p);setPose(true);viewport.current?.setRunPhase?.(p);}}/></label>
      <h3>Mesh &amp; Body Weight</h3>
      <p>Muscles: {muscles.length}</p>
      <p>Vertices: {(data.mesh.restPositions.length/3).toLocaleString()}</p>
      <p>Triangles: {(data.mesh.indices.length/3).toLocaleString()}</p>
      <p>Fat voxels: {data.voxels.length.toLocaleString()}</p>
      <p>Voxelizer: {data.stats.buildMs.toFixed(1)} ms</p>
      <p>Bone (1.85 g/cm³): {data.bodyWeight.boneMassKg.toFixed(1)} kg</p>
      <p>Muscle (1.06 g/cm³): {data.bodyWeight.muscleMassKg.toFixed(1)} kg</p>
      <p>Fat (0.916 g/cm³): {data.bodyWeight.fatMassKg.toFixed(1)} kg</p>
      <p><strong>Total Weight: {data.bodyWeight.totalBodyWeightKg.toFixed(1)} kg</strong></p>
      <p style={{color:'#91baf0'}}>{status}</p>
    </aside>
  </div>;
}
