import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import {
  buildMuscleLatticeLines,
  buildMuscleMeshData,
  getMuscleStationFrames,
} from '../anatomy/muscles';
import { createRunRigCache, evaluateRunPose, type RunRigCache } from '../anatomy/runCycle';
import { buildSkinCageLines, getSkinBranchFrames } from '../anatomy/skin';
import {
  computeCyclePoke,
  createFatSimBuffers,
  deformSkinMesh,
  resetFatSimBuffers,
  type ActivePokeInput,
  type FatSimBuffers,
} from '../anatomy/softBody';
import type {
  ActiveSelection,
  BrushSettings,
  CameraPreset,
  EditMode,
  FatPhysicsSettings,
  FatVoxel,
  LayerVisibility,
  MuscleDef,
  PokeSettings,
  RunSettings,
  SkeletonBone,
  SkeletonJoint,
  SkinBranch,
  UnifiedSkinMeshData,
  Vec3,
  WheelTarget,
} from '../anatomy/types';
import {
  computeBrushSphereCenter,
  paintVoxelsWithSphereBrush,
  stiffnessToRgb,
} from '../anatomy/voxelizer';
import { createWebGpuFatSimulation, stepFatSimulationWithFallback, type WebGpuFatSimulation } from '../anatomy/webgpuSoftBody';
import { RunnerViewportControls } from '../scene/RunnerViewportControls';
import {
  createContactShadowTexture,
  createMuscleTextures,
  createSkinBumpTexture,
} from '../scene/textures';

export interface Viewport3DHandle {
  setCameraPreset: (preset: CameraPreset) => void;
  stepZoom: (dir: -1 | 1) => void;
}

interface Viewport3DProps {
  mode: EditMode;
  joints: SkeletonJoint[];
  bones: SkeletonBone[];
  muscles: MuscleDef[];
  skinBranches: SkinBranch[];
  unifiedSkin: UnifiedSkinMeshData;
  voxels: FatVoxel[];
  voxelPitch: number;
  bodyFat: number;
  layers: LayerVisibility;
  skinOpacity: number;
  runSettings: RunSettings;
  fatPhysics: FatPhysicsSettings;
  poke: PokeSettings;
  selectedMuscleId: string;
  selection: ActiveSelection | null;
  mirrorX: boolean;
  brush: BrushSettings;
  wheelTarget: WheelTarget;
  stiffnessMemoryRef: React.MutableRefObject<Map<string, number>>;
  onSelectMuscle: (muscleId: string) => void;
  onSelectNode: (sel: ActiveSelection | null) => void;
  onMuscleNodeDrag: (
    muscleId: string,
    stationIdx: number,
    nodeIdx: number,
    worldPos: Vec3,
  ) => void;
  onSkinNodeDrag: (
    branchId: string,
    ringIdx: number,
    nodeIdx: number,
    worldPos: Vec3,
  ) => void;
  onDragEnd: () => void;
  onBrushPainted: () => void;
  onWheelAdjust: (target: WheelTarget, deltaSign: number) => void;
}

interface HandleMeta {
  kind: 'muscle' | 'skin';
  ownerId: string;
  stationIndex: number;
  nodeIndex: number;
}

function detectSoftwareGl(): boolean {
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

export const RunnerViewport3D = forwardRef<Viewport3DHandle, Viewport3DProps>(function RunnerViewport3D(
  props,
  ref,
) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [contextLost, setContextLost] = useState(false);

  // Latest props ref so stable WebGL loop & handlers always read current state
  const propsRef = useRef(props);
  propsRef.current = props;

  // Imperative scene refs
  const sceneRefs = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: RunnerViewportControls;
    requestRender: () => void;
    characterRoot: THREE.Group;
    armatureGroup: THREE.Group;
    muscleGroup: THREE.Group;
    muscleLatticeGroup: THREE.Group;
    skinGroup: THREE.Group;
    skinCageGroup: THREE.Group;
    handleGroup: THREE.Group;
    voxelGroup: THREE.Group;
    brushGroup: THREE.Group;
    pokeProbeGroup: THREE.Group;
    jointMeshes: Map<string, { sphere: THREE.Mesh; cuff?: THREE.Mesh }>;
    boneMeshes: { bone: SkeletonBone; cyl: THREE.Mesh }[];
    boneIndexById: Map<string, number>;
    muscleMeshes: Map<string, { mesh: THREE.Mesh; boneIndex: number }>;
    skinMesh: THREE.Mesh | null;
    skinPosBuffer: Float32Array | null;
    skinNormBuffer: Float32Array | null;
    skinMat: THREE.MeshPhysicalMaterial;
    voxelInstanced: THREE.InstancedMesh | null;
    handleMeshes: THREE.Mesh[];
    rigCache: RunRigCache;
    simBuffers: FatSimBuffers;
    webGpuSimulation: Promise<WebGpuFatSimulation | null>;
    webGpuFailed: boolean;
    runPhase: number;
    travelPhase: number;
    pokePhase: number;
    wasSimActive: boolean;
    tissueSettling: boolean;
    brushOuterSphere: THREE.Mesh;
    brushWireSphere: THREE.Mesh;
    brushInnerSphere: THREE.Mesh;
    brushMirrorSphere: THREE.Mesh;
    brushSurfaceRing: THREE.Mesh;
    brushDepthLine: THREE.Line;
  } | null>(null);

  const lastSurfaceHitRef = useRef<{ point: Vec3; normal: Vec3 } | null>(null);
  const interactivePokeRef = useRef<ActivePokeInput | null>(null);

  useImperativeHandle(ref, () => ({
    setCameraPreset: (preset) => {
      sceneRefs.current?.controls.setPreset(preset);
    },
    stepZoom: (dir) => {
      sceneRefs.current?.controls.stepZoom(dir);
    },
  }));

  // Helper to update 3D spherical brush gizmo transform and sizing
  const updateBrushGizmo = (hit: { point: Vec3; normal: Vec3 } | null) => {
    const sr = sceneRefs.current;
    if (!sr) return;
    const { mode, brush } = propsRef.current;

    if (mode !== 'paint' || !hit) {
      sr.brushGroup.visible = false;
      return;
    }

    sr.brushGroup.visible = true;
    const center = computeBrushSphereCenter(hit.point, hit.normal, brush.depthMeters);
    const r = Math.max(0.008, brush.radiusMeters);
    const coreR = Math.max(0.003, r * (1 - brush.falloff));

    sr.brushOuterSphere.position.set(center[0], center[1], center[2]);
    sr.brushOuterSphere.scale.setScalar(r);

    sr.brushWireSphere.position.set(center[0], center[1], center[2]);
    sr.brushWireSphere.scale.setScalar(r);

    sr.brushInnerSphere.position.set(center[0], center[1], center[2]);
    sr.brushInnerSphere.scale.setScalar(coreR);
    sr.brushInnerSphere.visible = brush.falloff < 0.98;

    const [cr, cg, cb] =
      brush.polarity === 'reset'
        ? [0.45, 0.72, 0.92]
        : brush.polarity === 'smooth'
          ? [0.42, 0.85, 0.68]
          : stiffnessToRgb(brush.targetStiffness);
    (sr.brushOuterSphere.material as THREE.MeshBasicMaterial).color.setRGB(
      cr,
      cg,
      cb,
      THREE.SRGBColorSpace,
    );
    (sr.brushWireSphere.material as THREE.MeshBasicMaterial).color.setRGB(
      Math.min(1, cr + 0.18),
      Math.min(1, cg + 0.18),
      Math.min(1, cb + 0.18),
      THREE.SRGBColorSpace,
    );
    (sr.brushInnerSphere.material as THREE.MeshBasicMaterial).color.setRGB(
      cr,
      cg,
      cb,
      THREE.SRGBColorSpace,
    );

    sr.brushMirrorSphere.visible = brush.mirrorX;
    if (brush.mirrorX) {
      sr.brushMirrorSphere.position.set(-center[0], center[1], center[2]);
      sr.brushMirrorSphere.scale.setScalar(r);
    }

    sr.brushSurfaceRing.position.set(
      hit.point[0] + hit.normal[0] * 0.002,
      hit.point[1] + hit.normal[1] * 0.002,
      hit.point[2] + hit.normal[2] * 0.002,
    );
    const lookTarget = new THREE.Vector3(
      hit.point[0] + hit.normal[0],
      hit.point[1] + hit.normal[1],
      hit.point[2] + hit.normal[2],
    );
    sr.brushSurfaceRing.lookAt(lookTarget);

    const linePos = sr.brushDepthLine.geometry.attributes.position as THREE.BufferAttribute;
    linePos.setXYZ(0, hit.point[0], hit.point[1], hit.point[2]);
    linePos.setXYZ(1, center[0], center[1], center[2]);
    linePos.needsUpdate = true;
    sr.brushDepthLine.visible = brush.depthMeters > 0.002;
  };

  // 1. Mount Three.js scene ONCE
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = detectSoftwareGl();
    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
    });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.02;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    renderer.domElement.style.display = 'block';
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    container.appendChild(renderer.domElement);

    const handleContextLost = (e: Event) => {
      e.preventDefault();
      setContextLost(true);
    };
    const handleContextRestored = () => {
      setContextLost(false);
    };
    renderer.domElement.addEventListener('webglcontextlost', handleContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', handleContextRestored);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#14171d');
    scene.fog = new THREE.FogExp2('#14171d', 0.022);

    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    const envTex = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;
    pmremGenerator.dispose();

    const camera = new THREE.PerspectiveCamera(40, width / height, 0.05, 100);

    // 3-Point Warm/Cool Studio Lighting
    const hemiLight = new THREE.HemisphereLight(0xc8d8f0, 0x262932, 0.65);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfff1e0, 1.85);
    keyLight.position.set(1.8, 2.8, 2.2);
    if (!isSoftwareGl) {
      keyLight.castShadow = true;
      keyLight.shadow.mapSize.width = 1024;
      keyLight.shadow.mapSize.height = 1024;
      keyLight.shadow.camera.near = 0.5;
      keyLight.shadow.camera.far = 30;
      keyLight.shadow.camera.left = -12;
      keyLight.shadow.camera.right = 12;
      keyLight.shadow.camera.top = 12;
      keyLight.shadow.camera.bottom = -12;
      keyLight.shadow.bias = -0.0005;
      keyLight.shadow.normalBias = 0.02;
    }
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x9dc2ff, 1.15);
    rimLight.position.set(-1.9, 2.0, -2.1);
    scene.add(rimLight);

    // All anatomy layers travel together; the floor stays in world space.
    const characterRoot = new THREE.Group();
    characterRoot.name = 'RunnerCharacterRoot';

    // Wide, quiet ground plane with a subtle one-meter grid.
    const groundMat = new THREE.MeshStandardMaterial({
      color: '#1b2029',
      roughness: 0.96,
      metalness: 0.02,
    });
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(160, 160), groundMat);
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.025;
    ground.receiveShadow = !isSoftwareGl;
    scene.add(ground);

    const groundGrid = new THREE.GridHelper(160, 160, 0x46505f, 0x303844);
    groundGrid.position.y = -0.023;
    const gridMaterials = Array.isArray(groundGrid.material)
      ? groundGrid.material
      : [groundGrid.material];
    gridMaterials.forEach((material) => {
      material.transparent = true;
      material.opacity = 0.32;
      material.depthWrite = false;
    });
    scene.add(groundGrid);

    // Contact shadow moves with the runner, not with the fixed ground.
    const maxAniso = renderer.capabilities.getMaxAnisotropy();
    const contactShadowTex = createContactShadowTexture();
    const shadowDiscMat = new THREE.MeshBasicMaterial({
      map: contactShadowTex,
      transparent: true,
      opacity: 0.52,
      depthWrite: false,
    });
    const shadowDisc = new THREE.Mesh(new THREE.CircleGeometry(0.55, 32), shadowDiscMat);
    shadowDisc.rotation.x = -Math.PI / 2;
    shadowDisc.position.set(0, 0.004, 0);
    characterRoot.add(shadowDisc);

    // Procedural muscle & skin materials
    const muscleTex = createMuscleTextures(maxAniso);
    const skinBumpTex = createSkinBumpTexture(maxAniso);
    const muscleMatBase = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: muscleTex.map,
      bumpMap: muscleTex.bumpMap,
      bumpScale: 0.008,
      roughness: 0.5,
      metalness: 0.05,
    });
    const muscleMatSelected = new THREE.MeshStandardMaterial({
      color: 0xffd5c8,
      map: muscleTex.map,
      bumpMap: muscleTex.bumpMap,
      bumpScale: 0.01,
      roughness: 0.42,
      metalness: 0.08,
      emissive: new THREE.Color('#6b2018'),
      emissiveIntensity: 0.35,
    });

    const initialSkinOpacity = propsRef.current.skinOpacity;
    const skinMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#bc876e'),
      bumpMap: skinBumpTex,
      bumpScale: 0.0022,
      roughness: 0.45,
      metalness: 0.0,
      clearcoat: 0.12,
      clearcoatRoughness: 0.56,
      sheen: 0.25,
      sheenRoughness: 0.65,
      sheenColor: new THREE.Color('#eab8a0'),
      transparent: initialSkinOpacity < 0.99,
      opacity: initialSkinOpacity,
      depthWrite: initialSkinOpacity >= 0.95,
      side: THREE.FrontSide,
    });

    // Scene Layer Groups
    const armatureGroup = new THREE.Group();
    const muscleGroup = new THREE.Group();
    const muscleLatticeGroup = new THREE.Group();
    const skinGroup = new THREE.Group();
    const skinCageGroup = new THREE.Group();
    const handleGroup = new THREE.Group();
    const voxelGroup = new THREE.Group();
    const brushGroup = new THREE.Group();
    brushGroup.visible = false;

    const pokeProbeGroup = new THREE.Group();
    pokeProbeGroup.visible = false;
    const probeSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.025, 20, 16),
      new THREE.MeshStandardMaterial({
        color: 0xf59e0b,
        roughness: 0.25,
        metalness: 0.35,
        emissive: new THREE.Color('#7c2d12'),
        emissiveIntensity: 0.4,
      }),
    );
    const probeRing = new THREE.Mesh(
      new THREE.TorusGeometry(0.038, 0.0035, 10, 28),
      new THREE.MeshBasicMaterial({
        color: 0xfef3c7,
        transparent: true,
        opacity: 0.85,
      }),
    );
    const probeShaft = new THREE.Mesh(
      new THREE.CylinderGeometry(0.008, 0.01, 0.08, 12),
      new THREE.MeshStandardMaterial({
        color: 0xe2e8f0,
        roughness: 0.3,
        metalness: 0.65,
      }),
    );
    probeShaft.rotation.x = Math.PI / 2;
    probeShaft.position.z = -0.055;
    pokeProbeGroup.add(probeSphere, probeRing, probeShaft);

    characterRoot.add(
      armatureGroup,
      muscleGroup,
      muscleLatticeGroup,
      voxelGroup,
      skinGroup,
      skinCageGroup,
      handleGroup,
      brushGroup,
      pokeProbeGroup,
    );
    scene.add(characterRoot);

    // Build 3D Spherical Brush Gizmo
    const sphereGeo = new THREE.SphereGeometry(1, 22, 16);
    const brushOuterSphere = new THREE.Mesh(
      sphereGeo,
      new THREE.MeshBasicMaterial({
        color: 0xe58a3c,
        transparent: true,
        opacity: 0.24,
        depthWrite: false,
        depthTest: false,
      }),
    );
    brushOuterSphere.renderOrder = 20;
    const brushWireSphere = new THREE.Mesh(
      new THREE.SphereGeometry(1, 14, 10),
      new THREE.MeshBasicMaterial({
        color: 0xfbbf24,
        wireframe: true,
        transparent: true,
        opacity: 0.65,
        depthWrite: false,
        depthTest: false,
      }),
    );
    brushWireSphere.renderOrder = 21;
    const brushInnerSphere = new THREE.Mesh(
      sphereGeo,
      new THREE.MeshBasicMaterial({
        color: 0xe58a3c,
        transparent: true,
        opacity: 0.34,
        depthWrite: false,
        depthTest: false,
      }),
    );
    brushInnerSphere.renderOrder = 22;
    const brushMirrorSphere = new THREE.Mesh(
      new THREE.SphereGeometry(1, 12, 8),
      new THREE.MeshBasicMaterial({
        color: 0x94a3b8,
        wireframe: true,
        transparent: true,
        opacity: 0.32,
        depthWrite: false,
        depthTest: false,
      }),
    );
    brushMirrorSphere.renderOrder = 20;
    const brushSurfaceRing = new THREE.Mesh(
      new THREE.RingGeometry(0.011, 0.016, 24),
      new THREE.MeshBasicMaterial({
        color: 0xfef3c7,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.9,
        depthTest: false,
      }),
    );
    brushSurfaceRing.renderOrder = 23;
    const depthLineGeo = new THREE.BufferGeometry();
    depthLineGeo.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array([0, 0, 0, 0, 0, 0]), 3),
    );
    const brushDepthLine = new THREE.Line(
      depthLineGeo,
      new THREE.LineBasicMaterial({
        color: 0xfef3c7,
        transparent: true,
        opacity: 0.9,
        depthTest: false,
      }),
    );
    brushDepthLine.renderOrder = 23;
    brushGroup.add(
      brushOuterSphere,
      brushWireSphere,
      brushInnerSphere,
      brushMirrorSphere,
      brushSurfaceRing,
      brushDepthLine,
    );

    // Build initial Stick Armature
    const boneMat = new THREE.MeshStandardMaterial({
      color: 0xd6d2c8,
      roughness: 0.62,
      metalness: 0.12,
    });
    const jointMat = new THREE.MeshStandardMaterial({
      color: 0x8b95a5,
      roughness: 0.34,
      metalness: 0.68,
    });
    const cutoffMat = new THREE.MeshStandardMaterial({
      color: 0xe58a3c,
      roughness: 0.28,
      metalness: 0.72,
    });

    const unitCylGeo = new THREE.CylinderGeometry(1, 1, 1, 12);
    const unitSphereGeo = new THREE.SphereGeometry(1, 14, 12);
    const cuffGeo = new THREE.TorusGeometry(0.015, 0.0032, 10, 24);
    const upVec = new THREE.Vector3(0, 1, 0);

    const { joints, bones, voxels } = propsRef.current;
    const jointPosMap = new Map<string, THREE.Vector3>();
    const jointMeshes = new Map<string, { sphere: THREE.Mesh; cuff?: THREE.Mesh }>();

    for (const j of joints) {
      const pos = new THREE.Vector3(...j.position);
      jointPosMap.set(j.id, pos);
      const jMesh = new THREE.Mesh(unitSphereGeo, j.isCutoff ? cutoffMat : jointMat);
      jMesh.position.copy(pos);
      jMesh.scale.setScalar(j.radius);
      jMesh.castShadow = !isSoftwareGl;
      armatureGroup.add(jMesh);

      let cuff: THREE.Mesh | undefined;
      if (j.isCutoff) {
        cuff = new THREE.Mesh(cuffGeo, cutoffMat);
        cuff.position.copy(pos);
        cuff.rotation.x = Math.PI / 2;
        armatureGroup.add(cuff);
      }
      jointMeshes.set(j.id, { sphere: jMesh, cuff });
    }

    const boneMeshes: { bone: SkeletonBone; cyl: THREE.Mesh }[] = [];
    const boneIndexById = new Map<string, number>();

    bones.forEach((b, idx) => {
      boneIndexById.set(b.id, idx);
      const a = jointPosMap.get(b.from);
      const c = jointPosMap.get(b.to);
      if (!a || !c) return;
      const dir = new THREE.Vector3().subVectors(c, a);
      const len = dir.length();
      if (len < 1e-5) return;
      const mid = new THREE.Vector3().addVectors(a, c).multiplyScalar(0.5);
      const cyl = new THREE.Mesh(unitCylGeo, boneMat);
      cyl.position.copy(mid);
      cyl.scale.set(b.radius, len, b.radius);
      cyl.quaternion.setFromUnitVectors(upVec, dir.clone().normalize());
      cyl.castShadow = !isSoftwareGl;
      armatureGroup.add(cyl);
      boneMeshes.push({ bone: b, cyl });
    });

    const rigCache = createRunRigCache(joints, bones);
    const simBuffers = createFatSimBuffers(voxels, bones.length);
    const webGpuSimulation = createWebGpuFatSimulation(voxels, bones.length);

    // Pre-allocated scratch math objects (zero GC in render loop)
    const tmpVecA = new THREE.Vector3();
    const tmpVecB = new THREE.Vector3();
    const tmpDir = new THREE.Vector3();
    const tmpMid = new THREE.Vector3();
    const tmpMat4 = new THREE.Matrix4();

    // Paced on-demand + run-cycle animation loop (software WebGL safe!)
    let frameId = 0;
    let renderBusy = false;
    let renderDirty = false;
    let disposed = false;
    let lastTime = performance.now();

    function afterDraw(cb: () => void) {
      const gl = renderer.getContext() as WebGL2RenderingContext;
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

    async function applyAnimationStep(dt: number) {
      const sr = sceneRefs.current;
      if (!sr) return;
      const p = propsRef.current;

      const simDt = isSoftwareGl ? 0.032 : Math.min(Math.max(dt, 0.001), 0.05);
      const runActive =
        p.runSettings.playing && (p.mode === 'preview' || p.mode === 'armature');
      const editingMode = p.mode === 'muscle' || p.mode === 'skin' || p.mode === 'paint';

      // Travel on a broad oval while the same biomechanical run cycle drives the body.
      // The camera tracks the runner while the ground grid provides visible world motion.
      if (runActive) {
        sr.travelPhase = (sr.travelPhase + simDt * p.runSettings.speed * 0.22) % (Math.PI * 2);
        const theta = sr.travelPhase;
        const x = 5.5 * (1 - Math.cos(theta));
        const z = -4.4 * Math.sin(theta);
        const deltaX = x - sr.characterRoot.position.x;
        const deltaZ = z - sr.characterRoot.position.z;

        sr.characterRoot.position.set(x, 0, z);
        sr.characterRoot.rotation.y = Math.atan2(
          5.5 * Math.sin(theta),
          -4.4 * Math.cos(theta),
        );

        sr.controls.target.x += deltaX;
        sr.controls.target.z += deltaZ;
        sr.camera.position.x += deltaX;
        sr.camera.position.z += deltaZ;
        sr.camera.lookAt(sr.controls.target);
      } else if (editingMode) {
        // Keep sculpt/paint coordinates identical to the original editor's rest frame.
        const deltaX = -sr.characterRoot.position.x;
        const deltaZ = -sr.characterRoot.position.z;
        sr.characterRoot.position.set(0, 0, 0);
        sr.characterRoot.rotation.set(0, 0, 0);
        sr.controls.target.x += deltaX;
        sr.controls.target.z += deltaZ;
        sr.camera.position.x += deltaX;
        sr.camera.position.z += deltaZ;
        sr.camera.lookAt(sr.controls.target);
      }
      sr.characterRoot.updateMatrixWorld(true);

      const cyclePokeActive = p.mode === 'preview' && p.poke.preset !== 'none';
      const manualPoke = p.mode === 'preview' ? interactivePokeRef.current : null;
      const manualPokeActive = Boolean(manualPoke && manualPoke.active);
      const simActive =
        runActive || cyclePokeActive || manualPokeActive || sr.tissueSettling;

      const transitioningToRest = !simActive && sr.wasSimActive;
      if (transitioningToRest) {
        resetFatSimBuffers(sr.simBuffers);
        sr.tissueSettling = false;
      }

      if (runActive) {
        // Reverse the previous phase progression: it read as a backward run.
        sr.runPhase -= simDt * p.runSettings.speed * 8.8;
        sr.pokePhase = sr.runPhase;
      } else if (cyclePokeActive) {
        sr.pokePhase += simDt * 5.6;
      } else if (!simActive && !sr.wasSimActive) {
        sr.pokeProbeGroup.visible = false;
        return;
      }
      sr.wasSimActive = simActive;

      const pose = evaluateRunPose(sr.rigCache, sr.runPhase, runActive);

      const activePoke: ActivePokeInput | null = manualPokeActive
        ? manualPoke
        : cyclePokeActive
          ? computeCyclePoke(
              p.poke.preset,
              sr.pokePhase,
              p.poke.force,
              p.bones,
              pose.boneSkinMatrices,
              p.bodyFat,
            )
          : null;

      if (activePoke) {
        sr.pokeProbeGroup.visible = true;
        // Offset visible sphere back slightly along -dir so sphere surface contacts the indented skin
        sr.pokeProbeGroup.position.set(
          activePoke.probePos[0] - activePoke.dir[0] * 0.022,
          activePoke.probePos[1] - activePoke.dir[1] * 0.022,
          activePoke.probePos[2] - activePoke.dir[2] * 0.022,
        );
        tmpVecA.set(
          activePoke.probePos[0] + activePoke.dir[0],
          activePoke.probePos[1] + activePoke.dir[1],
          activePoke.probePos[2] + activePoke.dir[2],
        );
        sr.pokeProbeGroup.lookAt(tmpVecA);
      } else {
        sr.pokeProbeGroup.visible = false;
      }

      const backend = sr.webGpuFailed ? null : await sr.webGpuSimulation;
      const { maxDisp, webGpuFailed } = await stepFatSimulationWithFallback(
        backend,
        sr.simBuffers,
        p.voxels,
        pose.boneSkinMatrices,
        pose.boneCenters,
        simDt,
        // Running faster raises inertial acceleration roughly with speed squared.
        // Compensate non-linearly so higher run speeds add energy without exploding tissue motion.
        p.runSettings.jiggleScale *
          Math.pow(1 / Math.max(1, p.runSettings.speed), 1.25),
        runActive,
        p.fatPhysics,
        activePoke,
      );
      if (webGpuFailed) sr.webGpuFailed = true;
      sr.tissueSettling = maxDisp > 0.0005 && (cyclePokeActive || manualPokeActive || sr.tissueSettling || runActive);

      // Deform unified outer skin mesh
      if (sr.skinMesh && sr.skinPosBuffer && sr.skinNormBuffer) {
        deformSkinMesh(
          p.unifiedSkin,
          pose.boneSkinMatrices,
          sr.simBuffers.voxelDisp,
          sr.skinPosBuffer,
          sr.skinNormBuffer,
          simActive,
        );
        const geo = sr.skinMesh.geometry;
        (geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
        (geo.attributes.normal as THREE.BufferAttribute).needsUpdate = true;
      }

      // Transform Stick Armature joints & bones
      if (p.layers.skeleton || transitioningToRest) {
        for (const j of p.joints) {
          const pos = pose.jointPositions.get(j.id);
          const jm = sr.jointMeshes.get(j.id);
          if (pos && jm) {
            jm.sphere.position.set(pos[0], pos[1], pos[2]);
            if (jm.cuff) jm.cuff.position.set(pos[0], pos[1], pos[2]);
          }
        }
        for (const bm of sr.boneMeshes) {
          const a = pose.jointPositions.get(bm.bone.from);
          const c = pose.jointPositions.get(bm.bone.to);
          if (!a || !c) continue;
          tmpVecA.set(a[0], a[1], a[2]);
          tmpVecB.set(c[0], c[1], c[2]);
          tmpDir.subVectors(tmpVecB, tmpVecA);
          const len = tmpDir.length();
          if (len > 1e-5) {
            tmpMid.addVectors(tmpVecA, tmpVecB).multiplyScalar(0.5);
            bm.cyl.position.copy(tmpMid);
            bm.cyl.scale.set(bm.bone.radius, len, bm.bone.radius);
            tmpDir.multiplyScalar(1 / len);
            bm.cyl.quaternion.setFromUnitVectors(upVec, tmpDir);
          }
        }
      }

      // Transform anatomical muscles via their bound bone skinning matrix
      if (p.layers.muscles || transitioningToRest) {
        sr.muscleMeshes.forEach(({ mesh, boneIndex }) => {
          mesh.matrixAutoUpdate = false;
          mesh.matrix.fromArray(pose.boneSkinMatrices, boneIndex * 16);
          mesh.matrixWorldNeedsUpdate = true;
        });
      }

      // Update fat voxel world positions only when visible through translucent/hidden skin
      const fatVisible = p.layers.fat && (p.skinOpacity < 0.98 || !p.layers.skin);
      if (sr.voxelInstanced && fatVisible) {
        const wp = sr.simBuffers.voxelWorldPos;
        const count = Math.min(sr.voxelInstanced.count, sr.simBuffers.voxelCount);
        for (let i = 0; i < count; i++) {
          const i3 = i * 3;
          tmpMat4.makeTranslation(wp[i3], wp[i3 + 1], wp[i3 + 2]);
          sr.voxelInstanced.setMatrixAt(i, tmpMat4);
        }
        sr.voxelInstanced.instanceMatrix.needsUpdate = true;
      }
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

        const stillMoving = controls.update(dt);
        await applyAnimationStep(dt);
        if (disposed) {
          renderBusy = false;
          return;
        }
        renderer.render(scene, camera);

        const p = propsRef.current;
        const keepRunning =
          (p.runSettings.playing && (p.mode === 'preview' || p.mode === 'armature')) ||
          (p.mode === 'preview' &&
            (p.poke.preset !== 'none' ||
              Boolean(interactivePokeRef.current?.active) ||
              Boolean(sceneRefs.current?.tissueSettling)));

        const done = () => {
          renderBusy = false;
          if (
            renderDirty ||
            wasDirty ||
            stillMoving ||
            controls.hasActiveTransition() ||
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

    const controls = new RunnerViewportControls(camera, renderer.domElement, requestRender);

    sceneRefs.current = {
      renderer,
      scene,
      camera,
      controls,
      requestRender,
      characterRoot,
      armatureGroup,
      muscleGroup,
      muscleLatticeGroup,
      skinGroup,
      skinCageGroup,
      handleGroup,
      voxelGroup,
      brushGroup,
      pokeProbeGroup,
      jointMeshes,
      boneMeshes,
      boneIndexById,
      muscleMeshes: new Map(),
      skinMesh: null,
      skinPosBuffer: null,
      skinNormBuffer: null,
      skinMat,
      voxelInstanced: null,
      handleMeshes: [],
      rigCache,
      simBuffers,
      webGpuSimulation,
      webGpuFailed: false,
      runPhase: 0.4,
      travelPhase: 0,
      pokePhase: 1.5,
      wasSimActive: false,
      tissueSettling: false,
      brushOuterSphere,
      brushWireSphere,
      brushInnerSphere,
      brushMirrorSphere,
      brushSurfaceRing,
      brushDepthLine,
    };

    muscleGroup.userData = { muscleMatBase, muscleMatSelected, isSoftwareGl };

    // Interaction Raycaster (LMB sculpting / painting + Wheel brush adjustments)
    const raycaster = new THREE.Raycaster();
    const pointerNdc = new THREE.Vector2();
    const dragPlane = new THREE.Plane();
    const dragIntersect = new THREE.Vector3();
    const camDir = new THREE.Vector3();

    let activeDragHandle: HandleMeta | null = null;
    let isPainting = false;
    let lastPaintStatsTime = 0;

    const updateNdc = (e: PointerEvent | WheelEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    };

    const raycastSkinSurface = (): { point: Vec3; normal: Vec3 } | null => {
      const sr = sceneRefs.current;
      if (!sr || !sr.skinMesh) return null;
      raycaster.setFromCamera(pointerNdc, camera);
      const hits = raycaster.intersectObject(sr.skinMesh, false);
      if (hits.length === 0) return null;
      const h = hits[0];
      const worldNormal = h.face
        ? h.face.normal.clone().transformDirection(h.object.matrixWorld).normalize()
        : new THREE.Vector3(0, 0, 1);
      const localPoint = sr.characterRoot.worldToLocal(h.point.clone());
      const localNormal = worldNormal
        .clone()
        .applyQuaternion(sr.characterRoot.quaternion.clone().invert())
        .normalize();
      return {
        point: [localPoint.x, localPoint.y, localPoint.z],
        normal: [localNormal.x, localNormal.y, localNormal.z],
      };
    };

    const paintAtHit = (hit: { point: Vec3; normal: Vec3 }) => {
      const sr = sceneRefs.current;
      if (!sr || !sr.voxelInstanced) return;
      const { voxels, brush, stiffnessMemoryRef, onBrushPainted } = propsRef.current;
      const changed = paintVoxelsWithSphereBrush(
        voxels,
        hit.point,
        hit.normal,
        brush,
        stiffnessMemoryRef.current,
      );
      if (changed.length > 0) {
        const tmpColor = new THREE.Color();
        for (let i = 0; i < changed.length; i++) {
          const idx = changed[i];
          const [r, g, b] = stiffnessToRgb(voxels[idx].stiffness);
          tmpColor.setRGB(r, g, b, THREE.SRGBColorSpace);
          sr.voxelInstanced.setColorAt(idx, tmpColor);
        }
        if (sr.voxelInstanced.instanceColor) {
          sr.voxelInstanced.instanceColor.needsUpdate = true;
        }
        requestRender();

        const now = performance.now();
        if (now - lastPaintStatsTime > 110) {
          lastPaintStatsTime = now;
          onBrushPainted();
        }
      }
    };

    const updateInteractivePoke = (hit: { point: Vec3; normal: Vec3 }, force: number) => {
      const dir: Vec3 = [-hit.normal[0], -hit.normal[1], -hit.normal[2]];
      interactivePokeRef.current = {
        active: true,
        worldPos: hit.point,
        dir,
        probePos: [
          hit.point[0] + dir[0] * force * 0.75,
          hit.point[1] + dir[1] * force * 0.75,
          hit.point[2] + dir[2] * force * 0.75,
        ],
        radius: 0.085,
        depth: force,
      };
      sceneRefs.current && (sceneRefs.current.tissueSettling = true);
      requestRender();
    };

    const onPointerDown = (e: PointerEvent) => {
      if (e.button !== 0 || controls.isNavigating()) return;
      if (e.getModifierState && e.getModifierState('Space')) return;

      updateNdc(e);
      const sr = sceneRefs.current;
      if (!sr) return;
      const p = propsRef.current;

      if (p.mode === 'preview') {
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
          lastSurfaceHitRef.current = hit;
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
          if (meta.kind === 'muscle') {
            p.onSelectMuscle(meta.ownerId);
          }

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
      if (controls.isNavigating()) return;
      updateNdc(e);
      const sr = sceneRefs.current;
      if (!sr) return;
      const p = propsRef.current;

      if (interactivePokeRef.current?.active && p.mode === 'preview') {
        const hit = raycastSkinSurface();
        if (hit) {
          updateInteractivePoke(hit, p.poke.force);
        }
        renderer.domElement.style.cursor = 'pointer';
        return;
      }

      if (activeDragHandle) {
        raycaster.setFromCamera(pointerNdc, camera);
        if (raycaster.ray.intersectPlane(dragPlane, dragIntersect)) {
          const localPos = sr.characterRoot.worldToLocal(dragIntersect.clone());
          const worldPos: Vec3 = [localPos.x, localPos.y, localPos.z];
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
        lastSurfaceHitRef.current = hit;
        updateBrushGizmo(hit);
        requestRender();
        if (isPainting && hit) {
          paintAtHit(hit);
        }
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
      if (interactivePokeRef.current) {
        interactivePokeRef.current = null;
        renderer.domElement.style.cursor = 'default';
        requestRender();
      }
      if (activeDragHandle) {
        activeDragHandle = null;
        renderer.domElement.style.cursor = 'default';
        propsRef.current.onDragEnd();
      }
      if (isPainting) {
        isPainting = false;
        propsRef.current.onBrushPainted();
      }
      try {
        renderer.domElement.releasePointerCapture(e.pointerId);
      } catch {
        // ignore
      }
    };

    const onWheel = (e: WheelEvent) => {
      const p = propsRef.current;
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

    const onResize = () => {
      const w = container.clientWidth || window.innerWidth;
      const h = container.clientHeight || window.innerHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      requestRender();
    };
    window.addEventListener('resize', onResize);

    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }
    requestRender();

    return () => {
      disposed = true;
      void webGpuSimulation.then((simulation) => simulation?.dispose());
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      window.removeEventListener('resize', onResize);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('wheel', onWheel);
      renderer.domElement.removeEventListener('webglcontextlost', handleContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', handleContextRestored);
      controls.dispose();
      renderer.dispose();
      envTex.dispose();
      ground.geometry.dispose();
      groundMat.dispose();
      groundGrid.geometry.dispose();
      gridMaterials.forEach((material) => material.dispose());
      contactShadowTex.dispose();
      muscleTex.map.dispose();
      muscleTex.bumpMap.dispose();
      skinBumpTex.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      sceneRefs.current = null;
    };
  }, []);

  // 2. Sync Blender wheel zoom, Run Cycle, Fat Physics & Poke Probe kick-off
  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;
    sr.controls.wheelZoomEnabled = props.mode !== 'paint';
    if (!props.runSettings.playing && props.poke.preset !== 'none') {
      sr.pokePhase = Math.max(sr.pokePhase, 1.4);
    }
    updateBrushGizmo(lastSurfaceHitRef.current);
    sr.requestRender();
  }, [props.mode, props.brush, props.runSettings, props.fatPhysics, props.poke]);

  // 3. Sync Layer Visibility & Skin Opacity
  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;

    const opaqueSkin = props.layers.skin && props.skinOpacity >= 0.98;
    const hideInteriorUnderOpaqueSkin = opaqueSkin && props.mode === 'preview';
    sr.armatureGroup.visible = props.layers.skeleton && !hideInteriorUnderOpaqueSkin;
    sr.muscleGroup.visible = props.layers.muscles && !hideInteriorUnderOpaqueSkin;
    // Fat drives skin deformation behind the scenes; render voxel cubes when skin is translucent or hidden
    sr.voxelGroup.visible = props.layers.fat && !opaqueSkin;
    sr.skinGroup.visible = props.layers.skin;

    sr.skinMat.transparent = props.skinOpacity < 0.99;
    sr.skinMat.opacity = props.skinOpacity;
    sr.skinMat.depthWrite = props.skinOpacity >= 0.95;
    sr.skinMat.needsUpdate = true;

    sr.muscleLatticeGroup.visible =
      props.mode === 'muscle' || props.layers.showAllLattices;
    sr.skinCageGroup.visible = props.mode === 'skin';
    sr.handleGroup.visible = props.mode === 'muscle' || props.mode === 'skin';

    if (sr.voxelInstanced) {
      const mat = sr.voxelInstanced.material as THREE.MeshStandardMaterial;
      const fatOpacity =
        props.mode === 'armature'
          ? 0.14
          : props.mode === 'muscle'
            ? 0.18
            : props.mode === 'skin'
              ? 0.36
              : 0.92;
      mat.transparent = fatOpacity < 0.99;
      mat.opacity = fatOpacity;
      mat.depthWrite = fatOpacity >= 0.9;
      mat.needsUpdate = true;
    }

    sr.requestRender();
  }, [props.layers, props.skinOpacity, props.mode]);

  // 4. Rebuild Muscle Meshes & 3D Lattices when muscles or selection change
  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;
    const { muscleMatBase, muscleMatSelected, isSoftwareGl } = sr.muscleGroup.userData as {
      muscleMatBase: THREE.MeshStandardMaterial;
      muscleMatSelected: THREE.MeshStandardMaterial;
      isSoftwareGl: boolean;
    };

    sr.muscleMeshes.forEach(({ mesh }) => {
      mesh.geometry.dispose();
      sr.muscleGroup.remove(mesh);
    });
    sr.muscleMeshes.clear();

    for (const m of props.muscles) {
      const data = buildMuscleMeshData(m, 12, 10);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(data.positions, 3));
      geo.setAttribute('normal', new THREE.BufferAttribute(data.normals, 3));
      geo.setAttribute('uv', new THREE.BufferAttribute(data.uvs, 2));
      geo.setIndex(new THREE.BufferAttribute(data.indices, 1));

      const isSel = props.mode === 'muscle' && m.id === props.selectedMuscleId;
      const mesh = new THREE.Mesh(geo, isSel ? muscleMatSelected : muscleMatBase);
      mesh.userData = { muscleId: m.id };
      mesh.castShadow = !isSoftwareGl;
      mesh.receiveShadow = !isSoftwareGl;
      const boneIndex = sr.boneIndexById.get(m.boneId) ?? 0;
      sr.muscleGroup.add(mesh);
      sr.muscleMeshes.set(m.id, { mesh, boneIndex });
    }

    // Rebuild 3D Lattice Lines
    while (sr.muscleLatticeGroup.children.length > 0) {
      const ch = sr.muscleLatticeGroup.children[0] as THREE.LineSegments;
      ch.geometry.dispose();
      (ch.material as THREE.Material).dispose();
      sr.muscleLatticeGroup.remove(ch);
    }

    for (const m of props.muscles) {
      const isSelected = m.id === props.selectedMuscleId;
      if (!isSelected && !props.layers.showAllLattices) continue;

      const { cagePositions, spinePositions } = buildMuscleLatticeLines(m);
      const cageGeo = new THREE.BufferGeometry();
      cageGeo.setAttribute('position', new THREE.BufferAttribute(cagePositions, 3));
      const cageMat = new THREE.LineBasicMaterial({
        color: isSelected ? 0xf59e0b : 0x64748b,
        transparent: true,
        opacity: isSelected ? 0.92 : 0.35,
      });
      sr.muscleLatticeGroup.add(new THREE.LineSegments(cageGeo, cageMat));

      const spineGeo = new THREE.BufferGeometry();
      spineGeo.setAttribute('position', new THREE.BufferAttribute(spinePositions, 3));
      const spineMat = new THREE.LineBasicMaterial({
        color: isSelected ? 0xfef3c7 : 0x94a3b8,
        transparent: true,
        opacity: isSelected ? 0.95 : 0.45,
      });
      sr.muscleLatticeGroup.add(new THREE.LineSegments(spineGeo, spineMat));
    }

    sr.requestRender();
  }, [props.muscles, props.selectedMuscleId, props.mode, props.layers.showAllLattices]);

  // 5. Rebuild Unified Human Skin Mesh & Editable Skin Cage Wireframe
  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;

    if (sr.skinMesh) {
      sr.skinMesh.geometry.dispose();
      sr.skinGroup.remove(sr.skinMesh);
      sr.skinMesh = null;
    }

    const { restPositions, restNormals, indices } = props.unifiedSkin;
    const posBuf = new Float32Array(restPositions);
    const normBuf = new Float32Array(restNormals);
    const vCount = restPositions.length / 3;
    const uvs = new Float32Array(vCount * 2);
    for (let i = 0; i < vCount; i++) {
      const x = restPositions[i * 3];
      const y = restPositions[i * 3 + 1];
      const z = restPositions[i * 3 + 2];
      uvs[i * 2] = Math.atan2(x, z) / (Math.PI * 2) + 0.5;
      uvs[i * 2 + 1] = y;
    }

    const geo = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(posBuf, 3);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    const normAttr = new THREE.BufferAttribute(normBuf, 3);
    normAttr.setUsage(THREE.DynamicDrawUsage);

    geo.setAttribute('position', posAttr);
    geo.setAttribute('normal', normAttr);
    geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geo.setIndex(new THREE.BufferAttribute(indices, 1));
    geo.computeBoundingSphere();

    const mesh = new THREE.Mesh(geo, sr.skinMat);
    const { isSoftwareGl } = sr.muscleGroup.userData as { isSoftwareGl: boolean };
    mesh.castShadow = !isSoftwareGl;
    mesh.receiveShadow = !isSoftwareGl;
    mesh.frustumCulled = false;

    sr.skinGroup.add(mesh);
    sr.skinMesh = mesh;
    sr.skinPosBuffer = posBuf;
    sr.skinNormBuffer = normBuf;
    sr.requestRender();
  }, [props.unifiedSkin]);

  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;

    while (sr.skinCageGroup.children.length > 0) {
      const ch = sr.skinCageGroup.children[0] as THREE.LineSegments;
      ch.geometry.dispose();
      (ch.material as THREE.Material).dispose();
      sr.skinCageGroup.remove(ch);
    }

    const cageMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.65,
    });
    for (const branch of props.skinBranches) {
      const verts = buildSkinCageLines(branch);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
      sr.skinCageGroup.add(new THREE.LineSegments(geo, cageMat));
    }

    sr.requestRender();
  }, [props.skinBranches]);

  // 6. Rebuild Interactive Control Point Handle Spheres (Muscle Lattice or Skin Cage)
  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;

    while (sr.handleGroup.children.length > 0) {
      const ch = sr.handleGroup.children[0] as THREE.Mesh;
      ch.geometry.dispose();
      (ch.material as THREE.Material).dispose();
      sr.handleGroup.remove(ch);
    }
    sr.handleMeshes = [];

    const sphereGeo = new THREE.SphereGeometry(1, 10, 8);

    if (props.mode === 'muscle') {
      const targetMuscle = props.muscles.find((m) => m.id === props.selectedMuscleId);
      if (targetMuscle) {
        const frames = getMuscleStationFrames(targetMuscle);
        frames.forEach((f, sIdx) => {
          const isCenterSel =
            props.selection?.kind === 'muscle' &&
            props.selection.ownerId === targetMuscle.id &&
            props.selection.stationIndex === sIdx &&
            props.selection.nodeIndex === -1;

          const cMesh = new THREE.Mesh(
            sphereGeo,
            new THREE.MeshBasicMaterial({
              color: isCenterSel ? 0xffffff : 0xfef08a,
            }),
          );
          cMesh.position.set(f.center[0], f.center[1], f.center[2]);
          cMesh.scale.setScalar(isCenterSel ? 0.014 : 0.011);
          cMesh.userData = {
            kind: 'muscle',
            ownerId: targetMuscle.id,
            stationIndex: sIdx,
            nodeIndex: -1,
          } satisfies HandleMeta;
          sr.handleGroup.add(cMesh);
          sr.handleMeshes.push(cMesh);

          for (let nIdx = 0; nIdx < 4; nIdx++) {
            const isNodeSel =
              props.selection?.kind === 'muscle' &&
              props.selection.ownerId === targetMuscle.id &&
              props.selection.stationIndex === sIdx &&
              props.selection.nodeIndex === nIdx;

            const nPos = f.nodePositions[nIdx];
            const nMesh = new THREE.Mesh(
              sphereGeo,
              new THREE.MeshBasicMaterial({
                color: isNodeSel ? 0xffffff : 0xe58a3c,
              }),
            );
            nMesh.position.set(nPos[0], nPos[1], nPos[2]);
            nMesh.scale.setScalar(isNodeSel ? 0.012 : 0.0085);
            nMesh.userData = {
              kind: 'muscle',
              ownerId: targetMuscle.id,
              stationIndex: sIdx,
              nodeIndex: nIdx,
            } satisfies HandleMeta;
            sr.handleGroup.add(nMesh);
            sr.handleMeshes.push(nMesh);
          }
        });
      }
    } else if (props.mode === 'skin') {
      for (const branch of props.skinBranches) {
        const frames = getSkinBranchFrames(branch);
        frames.forEach((f, rIdx) => {
          for (let nIdx = 0; nIdx < 4; nIdx++) {
            const isSel =
              props.selection?.kind === 'skin' &&
              props.selection.ownerId === branch.id &&
              props.selection.stationIndex === rIdx &&
              props.selection.nodeIndex === nIdx;
            const nPos = f.nodePositions[nIdx];
            const nMesh = new THREE.Mesh(
              sphereGeo,
              new THREE.MeshBasicMaterial({
                color: isSel ? 0xffffff : 0x38bdf8,
              }),
            );
            nMesh.position.set(nPos[0], nPos[1], nPos[2]);
            nMesh.scale.setScalar(isSel ? 0.018 : 0.0135);
            nMesh.userData = {
              kind: 'skin',
              ownerId: branch.id,
              stationIndex: rIdx,
              nodeIndex: nIdx,
            } satisfies HandleMeta;
            sr.handleGroup.add(nMesh);
            sr.handleMeshes.push(nMesh);
          }
        });
      }
    }

    sr.requestRender();
  }, [props.mode, props.muscles, props.skinBranches, props.selectedMuscleId, props.selection]);

  // 7. Rebuild Fat Voxels InstancedMesh & Soft-Body Buffers
  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;

    if (sr.voxelInstanced) {
      sr.voxelInstanced.geometry.dispose();
      (sr.voxelInstanced.material as THREE.Material).dispose();
      sr.voxelGroup.remove(sr.voxelInstanced);
      sr.voxelInstanced = null;
    }

    const voxels = props.voxels;
    sr.simBuffers = createFatSimBuffers(voxels, props.bones.length);

    if (voxels.length === 0) {
      sr.requestRender();
      return;
    }

    const boxSize = props.voxelPitch * 0.76;
    const geo = new THREE.BoxGeometry(boxSize, boxSize, boxSize);
    const fatOpacity =
      props.mode === 'armature'
        ? 0.14
        : props.mode === 'muscle'
          ? 0.18
          : props.mode === 'skin'
            ? 0.36
            : 0.92;
    const mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.44,
      metalness: 0.04,
      transparent: fatOpacity < 0.99,
      opacity: fatOpacity,
      depthWrite: fatOpacity >= 0.9,
    });
    const inst = new THREE.InstancedMesh(geo, mat, voxels.length);
    inst.frustumCulled = false;

    const dummy = new THREE.Object3D();
    const color = new THREE.Color();

    for (let i = 0; i < voxels.length; i++) {
      const v = voxels[i];
      dummy.position.set(v.x, v.y, v.z);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);

      const [r, g, b] = stiffnessToRgb(v.stiffness);
      color.setRGB(r, g, b, THREE.SRGBColorSpace);
      inst.setColorAt(i, color);
    }

    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
    inst.computeBoundingSphere();

    sr.voxelGroup.add(inst);
    sr.voxelInstanced = inst;
    sr.requestRender();
  }, [props.voxels, props.voxelPitch, props.bones.length]);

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
