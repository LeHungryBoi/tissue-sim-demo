/*
 * Purpose: Creates and disposes the full Three.js anatomy viewport scene and runtime.
 * Inputs: CreateAnatomyViewportSceneOptions (variant, container, props, GL flags).
 * Outputs: AnatomyViewportSceneSetup with the scene runtime and a dispose() function.
 * To change per-frame updates, edit viewportFrameStep.ts; not this setup file.
 */
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { createMuscleSimBuffers } from '../anatomy/musclePhysics';
import { createRunRigCache } from '../anatomy/runCycle';
import { createOsteologyProxies } from '../anatomy/skeleton';
import { createFatSimBuffers, createSelfCollisionContext } from '../anatomy/softBody';
import { createLegacyFatSimBuffers } from '../anatomy/legacySoftBody';
import type { SkeletonBone } from '../anatomy/types';
import {
  buildAllOsteologyMeshes,
  createCartilageMaterial,
  createOsteologicalBoneGeometry,
  DETAILED_OSTEOLOGY_REPLACED_BONES,
} from './armatureGeometry';
import { BlenderViewportControls } from './blenderControls';
import { createOrbitPivotResolver } from './orbitPivot';
import { RunnerViewportControls } from './RunnerViewportControls';
import {
  createContactShadowTexture,
  createMuscleTextures,
  createPlinthTexture,
  createSkinBumpTexture,
} from './textures';
import { createBrushGizmoGroup, createPokeProbeGroup } from './viewportGizmos';
import type {
  AnatomyViewportSceneRuntime,
  OsteoMeshRuntimeEntry,
  ViewportControlsAdapter,
  ViewportVariant,
} from '../components/viewportRuntimeTypes';
import type { Viewport3DProps } from '../components/viewportTypes';

export interface CreateAnatomyViewportSceneOptions {
  variant: ViewportVariant;
  container: HTMLDivElement;
  initialProps: Viewport3DProps;
  isSoftwareGl: boolean;
  requestRender: () => void;
  onContextLost: () => void;
  onContextRestored: () => void;
}

export interface AnatomyViewportSceneSetup {
  runtime: AnatomyViewportSceneRuntime;
  dispose: () => void;
}

export function createAnatomyViewportScene({
  variant,
  container,
  initialProps,
  isSoftwareGl,
  requestRender,
  onContextLost,
  onContextRestored,
}: CreateAnatomyViewportSceneOptions): AnatomyViewportSceneSetup {
  const isRunner = variant === 'runner';
  const width = container.clientWidth || window.innerWidth;
  const height = container.clientHeight || window.innerHeight;

  const renderer = new THREE.WebGLRenderer({
    antialias: !isSoftwareGl,
    powerPreference: 'high-performance',
    ...(isRunner ? {} : { preserveDrawingBuffer: Boolean(initialProps.captureEnabled) }),
  });
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.02;
  renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
  renderer.setSize(width, height);
  renderer.shadowMap.enabled = !isSoftwareGl;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  renderer.domElement.style.display = 'block';
  renderer.domElement.style.width = '100%';
  renderer.domElement.style.height = '100%';
  container.appendChild(renderer.domElement);

  const handleContextLost = (e: Event) => {
    e.preventDefault();
    onContextLost();
  };
  renderer.domElement.addEventListener('webglcontextlost', handleContextLost);
  renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#14171d');
  scene.fog = new THREE.FogExp2('#14171d', isRunner ? 0.022 : 0.075);

  const pmremGenerator = new THREE.PMREMGenerator(renderer);
  const envTex = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environment = envTex;
  pmremGenerator.dispose();

  const camera = new THREE.PerspectiveCamera(40, width / height, 0.05, isRunner ? 100 : 30);

  const hemiLight = new THREE.HemisphereLight(0xc8d8f0, 0x262932, 0.65);
  scene.add(hemiLight);

  const keyLight = new THREE.DirectionalLight(0xfff1e0, 1.85);
  keyLight.position.set(1.8, 2.8, 2.2);
  if (!isSoftwareGl) {
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.width = 1024;
    keyLight.shadow.mapSize.height = 1024;
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = isRunner ? 30 : 8;
    keyLight.shadow.camera.left = isRunner ? -12 : -0.9;
    keyLight.shadow.camera.right = isRunner ? 12 : 0.9;
    keyLight.shadow.camera.top = isRunner ? 12 : 1.8;
    keyLight.shadow.camera.bottom = isRunner ? -12 : -0.2;
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.normalBias = 0.02;
  }
  scene.add(keyLight);

  const rimLight = new THREE.DirectionalLight(0x9dc2ff, 1.15);
  rimLight.position.set(-1.9, 2.0, -2.1);
  scene.add(rimLight);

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

  const characterRoot = isRunner ? new THREE.Group() : undefined;
  const stageDisposable: { dispose: () => void }[] = [];

  if (characterRoot) {
    characterRoot.name = 'RunnerCharacterRoot';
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

    characterRoot.add(shadowDisc);
    scene.add(characterRoot);
    stageDisposable.push(ground.geometry, groundMat, groundGrid.geometry, ...gridMaterials);
  } else {
    const plinthTex = createPlinthTexture(maxAniso);
    const plinthMat = new THREE.MeshStandardMaterial({
      map: plinthTex,
      roughness: 0.72,
      metalness: 0.15,
    });
    const plinthMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.95, 1.02, 0.04, 48), plinthMat);
    plinthMesh.position.set(0, -0.02, 0);
    plinthMesh.receiveShadow = !isSoftwareGl;
    scene.add(plinthMesh);
    scene.add(shadowDisc);
    stageDisposable.push(plinthTex, plinthMesh.geometry, plinthMat);
  }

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

  const initialSkinOpacity = initialProps.skinOpacity;
  const skinMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#bc876e'),
    bumpMap: skinBumpTex,
    bumpScale: initialProps.skinBumpScale ?? 0.0004,
    roughness: 0.38,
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
  const skinWireMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color('#0f172a'),
    wireframe: true,
    transparent: true,
    opacity: 0.30,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });
  const fasciaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    vertexColors: true,
    roughness: 0.36,
    metalness: 0.02,
    sheen: 0.58,
    sheenRoughness: 0.42,
    sheenColor: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#353028'),
    emissiveIntensity: 0.18,
    transparent: true,
    opacity: 0.42,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 1,
    side: THREE.FrontSide,
  });

  const armatureGroup = new THREE.Group();
  const muscleGroup = new THREE.Group();
  const muscleLatticeGroup = new THREE.Group();
  const fasciaGroup = new THREE.Group();
  const skinGroup = new THREE.Group();
  const skinCageGroup = new THREE.Group();
  const handleGroup = new THREE.Group();
  const voxelGroup = new THREE.Group();

  const gizmo = createBrushGizmoGroup();
  const pokeProbeGroup = createPokeProbeGroup();

  const inspectMarker = new THREE.Mesh(
    new THREE.SphereGeometry(0.011, 14, 12),
    new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false }),
  );
  inspectMarker.renderOrder = 30;
  inspectMarker.visible = false;

  const pivotIndicatorMaterial = new THREE.MeshStandardMaterial({
    color: 0x22c55e,
    emissive: new THREE.Color(0x22ff66),
    emissiveIntensity: 1.2,
    roughness: 0.35,
    metalness: 0.0,
    transparent: true,
    opacity: 1,
    depthTest: false,
    depthWrite: false,
  });
  const pivotIndicator = new THREE.Mesh(
    new THREE.SphereGeometry(0.04, 20, 16),
    pivotIndicatorMaterial,
  );
  pivotIndicator.renderOrder = 30;
  pivotIndicator.visible = false;
  scene.add(pivotIndicator);

  const layerParent = characterRoot ?? scene;
  layerParent.add(
    armatureGroup,
    muscleGroup,
    muscleLatticeGroup,
    fasciaGroup,
    voxelGroup,
    skinGroup,
    skinCageGroup,
    handleGroup,
    gizmo.brushGroup,
    pokeProbeGroup,
    inspectMarker,
  );

  const boneMat = new THREE.MeshStandardMaterial({
    color: 0xe3ddd0,
    roughness: 0.50,
    metalness: 0.08,
  });
  const boneMatSelected = new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    emissive: new THREE.Color('#0284c7'),
    emissiveIntensity: 0.6,
    roughness: 0.35,
    metalness: 0.2,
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
  const cartilageMat = createCartilageMaterial();

  const unitCylGeo = createOsteologicalBoneGeometry(14);
  const unitSphereGeo = new THREE.SphereGeometry(1, 16, 12);
  const cuffGeo = new THREE.TorusGeometry(0.012, 0.0028, 10, 24);
  const upVec = new THREE.Vector3(0, 1, 0);

  const { joints, bones, voxels } = initialProps;
  const jointPosMap = new Map<string, THREE.Vector3>();
  const jointMeshes = new Map<string, { sphere: THREE.Mesh; cuff?: THREE.Mesh }>();

  for (const j of joints) {
    const pos = new THREE.Vector3(...j.position);
    jointPosMap.set(j.id, pos);
    const jMesh = new THREE.Mesh(unitSphereGeo, j.isCutoff ? cutoffMat : jointMat);
    jMesh.position.copy(pos);
    jMesh.scale.setScalar(j.isCutoff ? j.radius * 0.58 : j.radius * 0.88);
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
    if (DETAILED_OSTEOLOGY_REPLACED_BONES.has(b.id)) return;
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

  const osteoMeshes: OsteoMeshRuntimeEntry[] = buildAllOsteologyMeshes(
    joints,
    boneIndexById,
    boneMat,
    armatureGroup,
    !isSoftwareGl,
    cartilageMat,
  );

  const osteoProxies = createOsteologyProxies(joints);
  const muscleSimBuffers = createMuscleSimBuffers(initialProps.muscles, bones);
  const rigCache = createRunRigCache(joints, bones);
  const selfCollisionContext = createSelfCollisionContext();
  const simBuffers = createFatSimBuffers(voxels, bones);
  const initialFatSolver = initialProps.fatSolver;

  const controls = (
    isRunner
      ? new RunnerViewportControls(camera, renderer.domElement, requestRender)
      : new BlenderViewportControls(camera, renderer.domElement, requestRender)
  ) as ViewportControlsAdapter;

  const runtime: AnatomyViewportSceneRuntime = {
    variant,
    renderer,
    scene,
    camera,
    controls,
    requestRender,
    characterRoot,
    armatureGroup,
    muscleGroup,
    muscleLatticeGroup,
    fasciaGroup,
    skinGroup,
    skinCageGroup,
    handleGroup,
    voxelGroup,
    brushGroup: gizmo.brushGroup,
    pokeProbeGroup,
    jointMeshes,
    boneMeshes,
    osteoMeshes,
    osteoProxies,
    boneIndexById,
    muscleMeshes: new Map(),
    muscleSimBuffers,
    fasciaMesh: null,
    fasciaPosBuffer: null,
    fasciaNormBuffer: null,
    fasciaMat,
    skinMesh: null,
    skinWireMesh: null,
    skinPosBuffer: null,
    skinNormBuffer: null,
    skinColorAttr: null,
    skinMat,
    skinWireMat,
    inspectMarker,
    pivotIndicator,
    pivotIndicatorMaterial,
    pivotIndicatorActive: false,
    pivotIndicatorStartMs: 0,
    boneMatBase: boneMat,
    boneMatSelected,
    cartilageMat,
    voxelInstanced: null,
    handleMeshes: [],
    rigCache,
    selfCollisionContext,
    simBuffers,
    legacySimBuffers: initialFatSolver === 'legacy' ? createLegacyFatSimBuffers(voxels) : null,
    nedoLayer: null,
    voxelStiffnessDirty: false,
    activeFatSolver: initialFatSolver,
    simGeneration: 0,
    runPhase: 0.4,
    lastManualScrubPhase: null,
    manualScrubPhaseDelta: 0,
    manualScrubStepPending: false,
    travelPhase: 0,
    pokePhase: 1.5,
    wasSimActive: false,
    tissueSettling: false,
    lastPoseCheckKey: '',
    poseCheckSettleFrames: 0,
    brushOuterSphere: gizmo.brushOuterSphere,
    brushWireSphere: gizmo.brushWireSphere,
    brushInnerSphere: gizmo.brushInnerSphere,
    brushMirrorSphere: gizmo.brushMirrorSphere,
    brushSurfaceRing: gizmo.brushSurfaceRing,
    brushDepthLine: gizmo.brushDepthLine,
  };

  controls.orbitPivotResolver = createOrbitPivotResolver(runtime);
  controls.onOrbitPivotSet = (point) => {
    runtime.pivotIndicator.position.copy(point);
    runtime.pivotIndicator.visible = true;
    runtime.pivotIndicatorMaterial.opacity = 1;
    runtime.pivotIndicatorActive = true;
    runtime.pivotIndicatorStartMs = performance.now();
    runtime.requestRender();
  };

  muscleGroup.userData = { muscleMatBase, muscleMatSelected, isSoftwareGl };

  const dispose = () => {
    renderer.domElement.removeEventListener('webglcontextlost', handleContextLost);
    renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);
    controls.dispose();
    renderer.dispose();
    envTex.dispose();
    contactShadowTex.dispose();
    pivotIndicator.geometry.dispose();
    pivotIndicatorMaterial.dispose();
    for (const d of stageDisposable) d.dispose();
    muscleTex.map.dispose();
    muscleTex.bumpMap.dispose();
    skinBumpTex.dispose();
    fasciaMat.dispose();
    skinMat.dispose();
    skinWireMat.dispose();
    boneMat.dispose();
    boneMatSelected.dispose();
    jointMat.dispose();
    cutoffMat.dispose();
    cartilageMat.dispose();
    for (const om of runtime.osteoMeshes) om.mesh.geometry.dispose();
    if (renderer.domElement.parentNode === container) {
      container.removeChild(renderer.domElement);
    }
  };

  return { runtime, dispose };
}
