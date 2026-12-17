/*
 * Purpose: Procedural ribcage, cervical, lumbar, and pelvis osteology geometry builders.
 * Inputs: Scale factors, anchor Z positions, BASE_SPINE_THORAX_Z.
 * Outputs: Merged THREE.BufferGeometry for each skeletal region.
 * To change long-bone/patella geometry, edit armatureGeometry.ts; not this file.
 */
import * as THREE from 'three';
import { BASE_SPINE_THORAX_Z } from '../anatomy/skeleton';

export function mergeOsteologyGeometries(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const valid = parts.map((g) => (g.index ? g.toNonIndexed() : g));
  let totalVerts = 0;
  for (const g of valid) {
    totalVerts += g.attributes.position.count;
  }
  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  let cursor = 0;
  for (let pIdx = 0; pIdx < valid.length; pIdx++) {
    const g = valid[pIdx];
    const pos = g.attributes.position;
    let norm = g.attributes.normal;
    if (!norm) {
      g.computeVertexNormals();
      norm = g.attributes.normal;
    }
    for (let i = 0; i < pos.count; i++) {
      const i3 = (cursor + i) * 3;
      positions[i3] = pos.getX(i);
      positions[i3 + 1] = pos.getY(i);
      positions[i3 + 2] = pos.getZ(i);
      normals[i3] = norm.getX(i);
      normals[i3 + 1] = norm.getY(i);
      normals[i3 + 2] = norm.getZ(i);
    }
    cursor += pos.count;
    if (g !== parts[pIdx]) g.dispose();
  }
  for (const p of parts) p.dispose();
  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  merged.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  return merged;
}

export function scaleZAround(z: number, anchorZ: number, scale: number): number {
  return anchorZ + (z - anchorZ) * scale;
}

/**
 * Full 12-pair thoracic ribcage (true ribs 1-7, false ribs 8-10 joining costal cartilage arch,
 * floating ribs 11-12), thoracic vertebrae T1-T12 with spinous & transverse processes,
 * manubrium, sternal body, and xiphoid process in REST BODY SPACE (`b_thorax`).
 */
export function createRibcageOsteologyGeometry(
  ribScaleX = 1.0,
  ribScaleZ = 1.0,
  rScale = 1.0,
): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const sz = (z: number) => scaleZAround(z, BASE_SPINE_THORAX_Z, ribScaleZ);
  const tubeScale = 0.5 + 0.5 * rScale;

  for (let r = 0; r < 12; r++) {
    const isTrue = r < 7;
    const isFalseArch = r >= 7 && r < 10;
    const isFloating = r >= 10;
    const t = r / 11;
    const yPost = 1.430 - t * 0.295;
    const dropAnt = isFloating ? 0.048 + (r - 10) * 0.014 : 0.042 + t * 0.056;
    const yAnt = yPost - dropAnt;
    const baseWidthX = isFloating
      ? r === 10
        ? 0.106
        : 0.076
      : 0.068 + Math.sin(Math.pow(r / 9, 0.72) * Math.PI * 0.86) * 0.064;
    const widthX = baseWidthX * ribScaleX;
    const zBack = sz(-0.068 - Math.sin(t * Math.PI) * 0.018);
    const zFrontRaw = isTrue
      ? 0.068 + Math.sin((r / 6) * Math.PI * 0.78) * 0.020
      : isFalseArch
        ? 0.074 - (r - 7) * 0.018
        : r === 10
          ? -0.002
          : -0.028;
    const zFront = sz(zFrontRaw);
    const rTube = (isFloating ? 0.0038 : 0.0044 + (1 - Math.abs(t - 0.42)) * 0.0014) * tubeScale;

    for (const sign of [1, -1]) {
      let pts: THREE.Vector3[];
      if (isFloating) {
        pts = [
          new THREE.Vector3(sign * 0.014 * tubeScale, yPost, zBack + 0.008),
          new THREE.Vector3(sign * widthX * 0.68, yPost - dropAnt * 0.35, zBack - 0.006),
          new THREE.Vector3(sign * widthX, yAnt, zFront),
        ];
      } else {
        const xEnd = isTrue
          ? 0.016 * Math.sqrt(ribScaleX)
          : (0.048 + (r - 7) * 0.024) * ribScaleX;
        pts = [
          new THREE.Vector3(sign * 0.014 * tubeScale, yPost, zBack + 0.006),
          new THREE.Vector3(sign * widthX * 0.62, yPost - 0.008, zBack - 0.009),
          new THREE.Vector3(sign * widthX, (yPost + yAnt) * 0.5, sz(-0.008)),
          new THREE.Vector3(sign * widthX * 0.68, yAnt + 0.004, sz(zFrontRaw * 0.78)),
          new THREE.Vector3(sign * xEnd, yAnt, zFront),
        ];
      }
      const curve = new THREE.CatmullRomCurve3(pts);
      parts.push(new THREE.TubeGeometry(curve, isFloating ? 8 : 14, rTube, 6, false));
    }
  }

  for (const sign of [1, -1]) {
    const archCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(sign * 0.096 * ribScaleX, 1.100, sz(0.038)),
      new THREE.Vector3(sign * 0.074 * ribScaleX, 1.138, sz(0.062)),
      new THREE.Vector3(sign * 0.046 * ribScaleX, 1.178, sz(0.078)),
      new THREE.Vector3(sign * 0.014 * Math.sqrt(ribScaleX), 1.228, sz(0.088)),
    ]);
    parts.push(new THREE.TubeGeometry(archCurve, 10, 0.0052 * tubeScale, 6, false));
  }

  for (let v = 0; v < 12; v++) {
    const tv = v / 11;
    const yV = 1.132 + tv * 0.304;
    const zV = -0.042 - Math.sin(tv * Math.PI) * 0.028;
    const rBody = (0.0175 - tv * 0.003) * tubeScale;
    const disc = new THREE.CylinderGeometry(rBody, rBody + 0.001, 0.020, 8);
    disc.translate(0, yV, zV);
    parts.push(disc);

    const spinous = new THREE.BoxGeometry(0.007 * tubeScale, 0.015, 0.024 * tubeScale);
    spinous.rotateX(0.32);
    spinous.translate(0, yV - 0.007, zV - 0.020 * tubeScale);
    parts.push(spinous);

    const transverse = new THREE.BoxGeometry((0.056 - tv * 0.006) * Math.sqrt(ribScaleX), 0.008, 0.009 * tubeScale);
    transverse.translate(0, yV, zV - 0.011);
    parts.push(transverse);
  }

  // Sternum: single extruded plate with a wide manubrium, jugular notch, narrower body
  // and pointed xiphoid (was three floating boxes that read as a tie hanging off the ribs).
  const sternW = Math.sqrt(ribScaleX);
  const sternH = 0.010 * tubeScale;
  const sternShape = new THREE.Shape();
  sternShape.moveTo(-0.026 * sternW, 0.050);
  sternShape.quadraticCurveTo(-0.006 * sternW, 0.040, 0, 0.041);
  sternShape.quadraticCurveTo(0.006 * sternW, 0.040, 0.026 * sternW, 0.050);
  sternShape.lineTo(0.024 * sternW, 0.036);
  sternShape.lineTo(0.017 * sternW, 0.010);
  sternShape.lineTo(0.016 * sternW, -0.086);
  sternShape.quadraticCurveTo(0.010 * sternW, -0.104, 0, -0.112);
  sternShape.quadraticCurveTo(-0.010 * sternW, -0.104, -0.016 * sternW, -0.086);
  sternShape.lineTo(-0.017 * sternW, 0.010);
  sternShape.lineTo(-0.024 * sternW, 0.036);
  sternShape.closePath();
  const sternGeom = new THREE.ExtrudeGeometry(sternShape, {
    depth: sternH,
    bevelEnabled: true,
    bevelThickness: 0.0035,
    bevelSize: 0.0028,
    bevelSegments: 2,
    curveSegments: 6,
  });
  sternGeom.translate(0, 0, -sternH * 0.5);
  sternGeom.rotateX(-0.20);
  sternGeom.translate(0, 1.330, sz(0.072));
  parts.push(sternGeom);

  return mergeOsteologyGeometries(parts);
}

/**
 * Cervical vertebrae C4-C7 with spinous/transverse processes + anterior laryngeal cartilage (`b_neckBase`).
 */
export function createCervicalOsteologyGeometry(rScale = 1.0): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const sc = 0.6 + 0.4 * rScale;
  for (let v = 0; v < 4; v++) {
    const t = v / 3;
    const yV = 1.450 + t * 0.047;
    const zV = -0.030 + t * 0.011;
    const body = new THREE.CylinderGeometry(0.0125 * sc, 0.0135 * sc, 0.0125, 8);
    body.scale(1.15, 1.0, 0.85);
    body.translate(0, yV, zV);
    parts.push(body);

    const spinous = new THREE.BoxGeometry(0.006 * sc, 0.008, (v === 0 ? 0.026 : 0.018) * sc);
    spinous.translate(0, yV - 0.002, zV - (v === 0 ? 0.019 : 0.014) * sc);
    parts.push(spinous);

    const transverse = new THREE.BoxGeometry((0.044 - t * 0.006) * sc, 0.006, 0.008 * sc);
    transverse.translate(0, yV, zV - 0.006);
    parts.push(transverse);
  }

  const cricoid = new THREE.CylinderGeometry(0.010 * sc, 0.010 * sc, 0.012, 8);
  cricoid.translate(0, 1.462, 0.010);
  parts.push(cricoid);

  const thyroid = new THREE.CylinderGeometry(0.015 * sc, 0.012 * sc, 0.020, 6);
  thyroid.scale(1.05, 1.0, 0.92);
  thyroid.translate(0, 1.479, 0.014);
  parts.push(thyroid);

  const hyoidCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(-0.019 * sc, 1.500, 0.006),
    new THREE.Vector3(-0.014 * sc, 1.499, 0.022),
    new THREE.Vector3(0.0, 1.498, 0.028),
    new THREE.Vector3(0.014 * sc, 1.499, 0.022),
    new THREE.Vector3(0.019 * sc, 1.500, 0.006),
  ]);
  parts.push(new THREE.TubeGeometry(hyoidCurve, 10, 0.0032 * sc, 6, false));

  return mergeOsteologyGeometries(parts);
}

/** Procedural lumbar vertebral bodies (L1-L5) with spinous & transverse processes (`b_lumbar`). */
export function createLumbarOsteologyGeometry(
  widthScale = 1.0,
  rScale = 1.0,
): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const sc = 0.55 + 0.45 * rScale;
  for (let v = 0; v < 5; v++) {
    const t = v / 4;
    const yV = 0.978 + t * 0.128;
    const zV = -0.044 + Math.sin(t * Math.PI) * 0.017;
    const body = new THREE.CylinderGeometry(0.020 * sc, 0.021 * sc, 0.022, 10);
    body.scale(1.16, 1.0, 0.88);
    body.translate(0, yV, zV);
    parts.push(body);

    const spinous = new THREE.BoxGeometry(0.008 * sc, 0.017, 0.024 * sc);
    spinous.translate(0, yV - 0.003, zV - 0.022 * sc);
    parts.push(spinous);

    const transverse = new THREE.BoxGeometry((0.074 - t * 0.008) * Math.sqrt(widthScale), 0.009, 0.010 * sc);
    transverse.translate(0, yV, zV - 0.012);
    parts.push(transverse);
  }
  return mergeOsteologyGeometries(parts);
}

/**
 * Procedural iliac blades, iliac crests, anterior pubic symphysis, bilateral ischial tuberosities
 * & obturator rings, sacrum, and coccyx in REST BODY SPACE (`b_pelvisL`).
 */
export function createPelvisOsteologyGeometry(
  pelvisScaleX = 1.0,
  pelvisScaleZ = 1.0,
  rScale = 1.0,
): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const sz = (z: number) => scaleZAround(z, -0.056, pelvisScaleZ);
  const tubeScale = 0.55 + 0.45 * rScale;

  const sacrum = new THREE.CylinderGeometry(0.046 * Math.sqrt(pelvisScaleX), 0.017 * Math.sqrt(pelvisScaleX), 0.105, 10);
  sacrum.scale(1.05, 1.0, 0.44 * tubeScale);
  sacrum.rotateX(0.24);
  sacrum.translate(0, 0.918, -0.058);
  parts.push(sacrum);

  const coccyx = new THREE.ConeGeometry(0.013 * tubeScale, 0.032, 6);
  coccyx.scale(1.0, 1.0, 0.55);
  coccyx.rotateX(Math.PI + 0.35);
  coccyx.translate(0, 0.852, -0.070);
  parts.push(coccyx);

  // Pubic symphysis: fibrocartilage disc between the two pubic bodies (was a tilted floating cube).
  const symphysis = new THREE.CylinderGeometry(0.017 * tubeScale, 0.017 * tubeScale, 0.020, 12);
  symphysis.rotateZ(Math.PI * 0.5);
  symphysis.scale(1.0, 1.0, 0.55);
  symphysis.translate(0, 0.850, sz(0.044));
  parts.push(symphysis);

  for (const sign of [1, -1]) {
    // Thin fan-shaped iliac blade: flattens the wing and lets the crest rim + anterior border
    // define the silhouette instead of a solid egg-shaped lobe.
    const ilium = new THREE.SphereGeometry(0.066, 14, 12);
    ilium.scale(0.16 * tubeScale, 0.82, 0.64 * pelvisScaleZ);
    ilium.rotateZ(sign * -0.30);
    ilium.rotateY(sign * 0.34);
    ilium.translate(sign * 0.100 * pelvisScaleX, 0.952, sz(-0.022));
    parts.push(ilium);

    // Anterior border: ASIS -> AIIS -> acetabular rim (connects the wing to the hip socket).
    const antBorder = new THREE.CatmullRomCurve3([
      new THREE.Vector3(sign * 0.094 * pelvisScaleX, 0.866, sz(0.022)),
      new THREE.Vector3(sign * 0.104 * pelvisScaleX, 0.908, sz(0.040)),
      new THREE.Vector3(sign * 0.112 * pelvisScaleX, 0.950, sz(0.046)),
      new THREE.Vector3(sign * 0.116 * pelvisScaleX, 0.972, sz(0.030)),
      new THREE.Vector3(sign * 0.118 * pelvisScaleX, 0.992, sz(-0.012)),
    ]);
    parts.push(new THREE.TubeGeometry(antBorder, 12, 0.0075 * tubeScale, 6, false));

    const crestCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(sign * 0.040 * Math.sqrt(pelvisScaleX), 0.962, sz(-0.062)),
      new THREE.Vector3(sign * 0.118 * pelvisScaleX, 0.992, sz(-0.012)),
      new THREE.Vector3(sign * 0.114 * pelvisScaleX, 0.946, sz(0.042)),
      new THREE.Vector3(sign * 0.094 * pelvisScaleX, 0.872, sz(0.010)),
      new THREE.Vector3(sign * 0.014 * Math.sqrt(pelvisScaleX), 0.852, sz(0.046)),
    ]);
    parts.push(new THREE.TubeGeometry(crestCurve, 14, 0.009 * tubeScale, 6, false));

    const ischiumCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(sign * 0.088 * pelvisScaleX, 0.870, sz(-0.016)),
      new THREE.Vector3(sign * 0.074 * pelvisScaleX, 0.822, sz(-0.036)),
      new THREE.Vector3(sign * 0.056 * pelvisScaleX, 0.806, sz(-0.020)),
      new THREE.Vector3(sign * 0.032 * pelvisScaleX, 0.822, sz(0.018)),
      new THREE.Vector3(sign * 0.014 * Math.sqrt(pelvisScaleX), 0.842, sz(0.044)),
    ]);
    parts.push(new THREE.TubeGeometry(ischiumCurve, 12, 0.0085 * tubeScale, 6, false));

    const tuberosity = new THREE.SphereGeometry(0.014 * tubeScale, 8, 6);
    tuberosity.scale(0.85, 1.1, 1.0);
    tuberosity.translate(sign * 0.060 * pelvisScaleX, 0.808, sz(-0.028));
    parts.push(tuberosity);
  }

  return mergeOsteologyGeometries(parts);
}
