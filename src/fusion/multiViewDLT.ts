import {
  Ray3D,
  triangulateWeightedRays,
  vAdd,
  vCross,
  vDot,
  vNorm,
  vScale,
  vSub,
} from '../math/vecQuat';
import {
  CameraCalibration,
  CameraObservation,
  CameraRole,
  Landmark2D,
  StudioTuningConfig,
  Vec3,
} from '../types/vr';
import { Vec3OneEuroFilter } from './oneEuroFilter';

export interface CameraBasis {
  cal: CameraCalibration;
  right: Vec3;
  up: Vec3;
  forward: Vec3;
  fxNorm: number; // focal length in normalized width units [0..1]
  fyNorm: number;
}

export function buildCameraSet(cfg: StudioTuningConfig): CameraCalibration[] {
  const halfB = cfg.baselineMeters * 0.5;
  const zCam = -cfg.cameraDistanceMeters;

  return [
    {
      id: 'c300_wide',
      label: 'Anker PowerConf C300 (115° 廣角主鏡)',
      fovDiagDeg: 115,
      width: 1920,
      height: 1080,
      focalWeight: 1.0,
      position: [halfB, 1.32, zCam],
      lookAt: [0, 1.02, 0],
      active: true,
    },
    {
      id: 'phone_ultrawide',
      label: '手機超廣角 (~120° 全身立體副鏡)',
      fovDiagDeg: 120,
      width: 1280,
      height: 720,
      focalWeight: 1.0,
      position: [-halfB, 1.28, zCam],
      lookAt: [0, 1.02, 0],
      active: true,
    },
    {
      id: 'phone_main',
      label: '手機主鏡頭 (~78° 高解析手指特寫鏡)',
      fovDiagDeg: 78,
      width: 1280,
      height: 720,
      focalWeight: cfg.phoneMainFocalWeight,
      // Physically 1.8cm next to the phone ultra-wide sensor on the same phone body
      position: [-halfB + 0.018, 1.28, zCam],
      lookAt: [0, 1.16, -0.18], // Aimed directly at chest/hand interaction zone
      active: true,
    },
  ];
}

export function computeCameraBasis(cal: CameraCalibration): CameraBasis {
  const forward = vNorm(vSub(cal.lookAt, cal.position), [0, 0, 1]);
  const worldUp: Vec3 = [0, 1, 0];
  const right = vNorm(vCross(forward, worldUp), [1, 0, 0]);
  const up = vNorm(vCross(right, forward), [0, 1, 0]);

  const aspect = cal.width / cal.height;
  const diagRad = (cal.fovDiagDeg * Math.PI) / 180;
  const tanHalfDiag = Math.tan(diagRad * 0.5);
  const tanHalfH = tanHalfDiag / Math.sqrt(1 + aspect * aspect);
  const tanHalfW = tanHalfH * aspect;

  return {
    cal,
    right,
    up,
    forward,
    fxNorm: 0.5 / tanHalfW,
    fyNorm: 0.5 / tanHalfH,
  };
}

export function projectWorldToCamera(point: Vec3, cam: CameraBasis): Landmark2D | null {
  const rel = vSub(point, cam.cal.position);
  const z = vDot(rel, cam.forward);
  if (z <= 0.15) return null;

  const x = vDot(rel, cam.right);
  const y = vDot(rel, cam.up);

  const u = 0.5 + (x / z) * cam.fxNorm;
  const v = 0.5 - (y / z) * cam.fyNorm;

  if (u < 0.01 || u > 0.99 || v < 0.01 || v > 0.99) {
    return null;
  }

  // Smooth edge falloff for foveated main camera blending
  const marginU = Math.min(u, 1 - u);
  const marginV = Math.min(v, 1 - v);
  const edgeFade = Math.min(1, Math.min(marginU, marginV) / 0.08);

  return {
    u,
    v,
    zRel: z,
    visibility: Math.max(0.15, edgeFade),
  };
}

export function unprojectPixelToRay(lm: Landmark2D, cam: CameraBasis): Ray3D {
  const nx = (lm.u - 0.5) / cam.fxNorm;
  const ny = (0.5 - lm.v) / cam.fyNorm;
  const worldDir = vNorm(
    vAdd(cam.forward, vAdd(vScale(cam.right, nx), vScale(cam.up, ny)))
  );

  return {
    origin: cam.cal.position,
    dir: worldDir,
    weight: Math.max(0.05, lm.visibility) * cam.cal.focalWeight,
  };
}

export class MultiCameraFusionEngine {
  private bodyFilters: Vec3OneEuroFilter[] = Array.from(
    { length: 33 },
    () => new Vec3OneEuroFilter()
  );
  private leftHandFilters: Vec3OneEuroFilter[] = Array.from(
    { length: 21 },
    () => new Vec3OneEuroFilter()
  );
  private rightHandFilters: Vec3OneEuroFilter[] = Array.from(
    { length: 21 },
    () => new Vec3OneEuroFilter()
  );

  resetFilters(): void {
    this.bodyFilters.forEach((f) => f.reset());
    this.leftHandFilters.forEach((f) => f.reset());
    this.rightHandFilters.forEach((f) => f.reset());
  }

  /**
   * Fuse 1, 2, or 3 camera observations into calibrated SteamVR 3D space (meters, +Y up, +X right, -Z forward).
   */
  fuseFrame(
    observations: Map<CameraRole, CameraObservation>,
    cfg: StudioTuningConfig,
    timestampMs: number
  ): {
    body33: Vec3[];
    leftHand21: Vec3[] | null;
    rightHand21: Vec3[] | null;
    leftCamCount: number;
    rightCamCount: number;
  } {
    const cals = buildCameraSet(cfg);
    const bases = new Map<CameraRole, CameraBasis>();
    for (const c of cals) {
      bases.set(c.id, computeCameraBasis(c));
    }

    const activePoseObs = Array.from(observations.values()).filter(
      (o) => o.pose2D && o.pose2D.length === 33
    );

    // 1. Reconstruct 33 Body Landmarks
    const body33: Vec3[] = new Array(33);
    const primaryObs = observations.get('c300_wide') || activePoseObs[0];

    // Estimate monocular depth scale from shoulder pixel width when only 1 camera sees the body
    let monoBodyDepth = cfg.cameraDistanceMeters;
    if (primaryObs?.pose2D) {
      const lSh = primaryObs.pose2D[11];
      const rSh = primaryObs.pose2D[12];
      const camBase = bases.get(primaryObs.role)!;
      const pxSpan = Math.max(0.06, Math.hypot(lSh.u - rSh.u, lSh.v - rSh.v));
      const realShoulderMeters = 0.39 * (cfg.playerHeightMeters / 1.72);
      monoBodyDepth = Math.max(0.85, Math.min(3.2, (realShoulderMeters * camBase.fxNorm) / pxSpan));
    }

    for (let i = 0; i < 33; i++) {
      const rays: Ray3D[] = [];
      for (const [role, obs] of observations.entries()) {
        const lm = obs.pose2D?.[i];
        const base = bases.get(role);
        if (lm && base && lm.visibility > 0.2) {
          rays.push(unprojectPixelToRay(lm, base));
        }
      }

      let rawPt: Vec3 | null = triangulateWeightedRays(rays);

      // Single-camera monocular fallback using ray + MediaPipe relative 3D world offset
      if (!rawPt && primaryObs?.pose2D?.[i]) {
        const base = bases.get(primaryObs.role)!;
        const ray = unprojectPixelToRay(primaryObs.pose2D[i], base);
        const relZ = primaryObs.poseWorld3D?.[i]?.[2] ?? 0;
        const d = monoBodyDepth + relZ * 0.85;
        rawPt = vAdd(ray.origin, vScale(ray.dir, d));
      }

      if (!rawPt) {
        rawPt = [0, 1.0 + cfg.originOffsetY, 0];
      } else {
        rawPt = [rawPt[0], rawPt[1] + cfg.originOffsetY, rawPt[2]];
      }

      body33[i] = this.bodyFilters[i].filter(
        rawPt,
        timestampMs,
        cfg.filterMinCutoff,
        cfg.filterBeta,
        cfg.predictionMs
      );
    }

    // 2. Reconstruct Left & Right 21-point Hands with Foveated Main-Lens Priority
    const leftRes = this.fuseSingleHand(
      'left',
      observations,
      bases,
      body33[15], // MediaPipe Pose left wrist anchor
      this.leftHandFilters,
      cfg,
      timestampMs
    );

    const rightRes = this.fuseSingleHand(
      'right',
      observations,
      bases,
      body33[16], // MediaPipe Pose right wrist anchor
      this.rightHandFilters,
      cfg,
      timestampMs
    );

    return {
      body33,
      leftHand21: leftRes.joints,
      rightHand21: rightRes.joints,
      leftCamCount: leftRes.camCount,
      rightCamCount: rightRes.camCount,
    };
  }

  private fuseSingleHand(
    side: 'left' | 'right',
    observations: Map<CameraRole, CameraObservation>,
    bases: Map<CameraRole, CameraBasis>,
    bodyWristAnchor: Vec3,
    filters: Vec3OneEuroFilter[],
    cfg: StudioTuningConfig,
    timestampMs: number
  ): { joints: Vec3[] | null; camCount: number } {
    const validRoles: CameraRole[] = [];
    for (const [role, obs] of observations.entries()) {
      const h2d = side === 'left' ? obs.leftHand2D : obs.rightHand2D;
      if (h2d && h2d.length === 21) {
        validRoles.push(role);
      }
    }

    if (validRoles.length === 0) {
      return { joints: null, camCount: 0 };
    }

    const joints: Vec3[] = new Array(21);

    // Monocular palm-size depth estimation if only 1 camera sees this hand
    const firstRole = validRoles[0];
    const firstObs = observations.get(firstRole)!;
    const first2D = (side === 'left' ? firstObs.leftHand2D : firstObs.rightHand2D)!;
    const firstWorld = side === 'left' ? firstObs.leftHandWorld3D : firstObs.rightHandWorld3D;
    const firstBase = bases.get(firstRole)!;

    const palmSpanPx = Math.max(
      0.025,
      Math.hypot(first2D[5].u - first2D[17].u, first2D[5].v - first2D[17].v)
    );
    const realPalmWidthMeters = 0.084;
    const palmEstDepth = Math.max(
      0.35,
      Math.min(2.6, (realPalmWidthMeters * firstBase.fxNorm) / palmSpanPx)
    );
    const anchorDist = Math.hypot(
      bodyWristAnchor[0] - firstBase.cal.position[0],
      bodyWristAnchor[1] - firstBase.cal.position[1],
      bodyWristAnchor[2] - firstBase.cal.position[2]
    );
    const monoWristDepth = anchorDist * 0.65 + palmEstDepth * 0.35;

    for (let i = 0; i < 21; i++) {
      const rays: Ray3D[] = [];
      for (const role of validRoles) {
        const obs = observations.get(role)!;
        const h2d = (side === 'left' ? obs.leftHand2D : obs.rightHand2D)!;
        const base = bases.get(role)!;
        if (h2d[i] && h2d[i].visibility > 0.15) {
          rays.push(unprojectPixelToRay(h2d[i], base));
        }
      }

      let pt = triangulateWeightedRays(rays);

      if (!pt) {
        const ray = unprojectPixelToRay(first2D[i], firstBase);
        const relZ = firstWorld ? firstWorld[i][2] - firstWorld[0][2] : first2D[i].zRel * 0.12;
        pt = vAdd(ray.origin, vScale(ray.dir, monoWristDepth + relZ));
      } else {
        pt = [pt[0], pt[1] + cfg.originOffsetY, pt[2]];
      }

      //Slightly higher responsive beta on fingertips for crisp pinch feedback
      const fingerBeta = i === 4 || i === 8 || i === 12 ? cfg.filterBeta * 1.25 : cfg.filterBeta;
      joints[i] = filters[i].filter(
        pt,
        timestampMs,
        cfg.filterMinCutoff,
        fingerBeta,
        cfg.predictionMs
      );
    }

    return { joints, camCount: validRoles.length };
  }
}

/**
 * Generates realistic procedural full-body + 21-point 5-finger articulated motion
 * and projects it into all 3 heterogeneous cameras (Anker C300 115°, Phone UW 120°, Phone Main 78°)
 * so every DLT weight, FOV boundary transition, and 31-bone finger twist parameter can be tested live in AI Studio.
 */
export function generateSimulated3CamObservations(
  timestampMs: number,
  cfg: StudioTuningConfig
): Map<CameraRole, CameraObservation> {
  const t = timestampMs * 0.001;
  const hScale = cfg.playerHeightMeters / 1.72;

  const swayX = Math.sin(t * 0.9) * 0.07;
  const squatY = (Math.sin(t * 1.3) * 0.5 + 0.5) * -0.06;
  const hipCenter: Vec3 = [swayX, (0.94 + squatY) * hScale, 0];

  // Build 33 MediaPipe Pose landmarks in SteamVR world space (+X right, +Y up, -Z forward)
  const body: Vec3[] = Array.from({ length: 33 }, () => [0, 1, 0]);
  const headPos: Vec3 = [swayX * 1.1, (1.62 + squatY) * hScale, -0.03];
  body[0] = headPos; // Nose
  body[1] = vAdd(headPos, [-0.02, 0.03, 0.01]);
  body[2] = vAdd(headPos, [-0.032, 0.03, 0.01]); // Left eye
  body[3] = vAdd(headPos, [-0.045, 0.03, 0.02]);
  body[4] = vAdd(headPos, [0.02, 0.03, 0.01]);
  body[5] = vAdd(headPos, [0.032, 0.03, 0.01]); // Right eye
  body[6] = vAdd(headPos, [0.045, 0.03, 0.02]);
  body[7] = vAdd(headPos, [-0.075, 0.01, 0.05]); // Left ear
  body[8] = vAdd(headPos, [0.075, 0.01, 0.05]); // Right ear
  body[9] = vAdd(headPos, [-0.025, -0.04, 0.01]);
  body[10] = vAdd(headPos, [0.025, -0.04, 0.01]);

  // Shoulders (11: Left, 12: Right — note in player's body frame, player faces -Z toward cameras, so player's Left is -X, Right is +X)
  body[11] = [swayX - 0.19 * hScale, (1.40 + squatY) * hScale, 0.02];
  body[12] = [swayX + 0.19 * hScale, (1.40 + squatY) * hScale, 0.02];

  // Wrists wave between central foveated zone and wide outer zone to test 3-cam -> 2-cam handoff
  const leftWrist: Vec3 = [
    swayX - 0.20 + Math.sin(t * 1.1) * 0.14,
    (1.17 + Math.cos(t * 1.4) * 0.10 + squatY) * hScale,
    -0.28 + Math.sin(t * 0.8) * 0.08,
  ];
  const rightWrist: Vec3 = [
    swayX + 0.20 + Math.cos(t * 1.05) * 0.15,
    (1.20 + Math.sin(t * 1.35) * 0.10 + squatY) * hScale,
    -0.30 + Math.cos(t * 0.85) * 0.08,
  ];

  // Elbows (13: Left, 14: Right)
  body[13] = [
    (body[11][0] + leftWrist[0]) * 0.5 - 0.06,
    (body[11][1] + leftWrist[1]) * 0.5 - 0.09,
    (body[11][2] + leftWrist[2]) * 0.5 + 0.06,
  ];
  body[14] = [
    (body[12][0] + rightWrist[0]) * 0.5 + 0.06,
    (body[12][1] + rightWrist[1]) * 0.5 - 0.09,
    (body[12][2] + rightWrist[2]) * 0.5 + 0.06,
  ];

  body[15] = leftWrist;
  body[16] = rightWrist;
  body[17] = vAdd(leftWrist, [-0.02, 0.02, -0.07]);
  body[18] = vAdd(rightWrist, [0.02, 0.02, -0.07]);
  body[19] = vAdd(leftWrist, [0.01, 0.04, -0.08]);
  body[20] = vAdd(rightWrist, [-0.01, 0.04, -0.08]);
  body[21] = vAdd(leftWrist, [0.03, 0.03, -0.05]);
  body[22] = vAdd(rightWrist, [-0.03, 0.03, -0.05]);

  // Hips (23: Left, 24: Right)
  body[23] = [hipCenter[0] - 0.11 * hScale, hipCenter[1], 0.01];
  body[24] = [hipCenter[0] + 0.11 * hScale, hipCenter[1], 0.01];

  // Knees (25: Left, 26: Right)
  const stepL = Math.max(0, Math.sin(t * 1.4)) * 0.06;
  const stepR = Math.max(0, -Math.sin(t * 1.4)) * 0.06;
  body[25] = [hipCenter[0] - 0.12 * hScale, (0.50 + squatY * 0.5 + stepL * 0.6) * hScale, -0.04 - stepL];
  body[26] = [hipCenter[0] + 0.12 * hScale, (0.50 + squatY * 0.5 + stepR * 0.6) * hScale, -0.04 - stepR];

  // Ankles (27: Left, 28: Right), Heels (29, 30), Foot Index / Toes (31, 32)
  body[27] = [-0.13 * hScale + swayX * 0.25, 0.08 + stepL, -stepL * 0.8];
  body[28] = [0.13 * hScale + swayX * 0.25, 0.08 + stepR, -stepR * 0.8];
  body[29] = vAdd(body[27], [0, -0.05, 0.05]);
  body[30] = vAdd(body[28], [0, -0.05, 0.05]);
  body[31] = vAdd(body[27], [-0.015, -0.05, -0.14]);
  body[32] = vAdd(body[28], [0.015, -0.05, -0.14]);

  // Synthesize articulated 21-point Left & Right Hands with alternating AVP pinch & finger-wave gestures
  const leftHand = synthesizeProceduralHand('left', leftWrist, t);
  const rightHand = synthesizeProceduralHand('right', rightWrist, t + 1.3);

  const cals = buildCameraSet(cfg);
  const result = new Map<CameraRole, CameraObservation>();

  for (const cal of cals) {
    const base = computeCameraBasis(cal);
    // Tiny realistic sub-pixel detector jitter (smaller on high-PPD phone_main!)
    const pxNoise = cal.id === 'phone_main' ? 0.00045 : 0.0011;

    const pose2D = body.map((pt, idx) => {
      const p = projectWorldToCamera(pt, base);
      if (!p) return { u: 0.5, v: 0.5, zRel: 1.5, visibility: 0 };
      return {
        u: p.u + Math.sin(t * 17 + idx * 3.1) * pxNoise,
        v: p.v + Math.cos(t * 19 + idx * 2.7) * pxNoise,
        zRel: pt[2],
        visibility: p.visibility,
      };
    });

    const projectHand = (pts: Vec3[]): Landmark2D[] | null => {
      const mapped = pts.map((pt, idx) => {
        const p = projectWorldToCamera(pt, base);
        if (!p) return null;
        return {
          u: p.u + Math.sin(t * 23 + idx * 1.9) * pxNoise,
          v: p.v + Math.cos(t * 21 + idx * 2.3) * pxNoise,
          zRel: pt[2] - pts[0][2],
          visibility: p.visibility,
        };
      });
      // If more than half of the hand falls outside this lens's FOV (e.g. outside phone_main 78°), drop detection for that lens
      const visibleCount = mapped.filter((m) => m !== null).length;
      if (visibleCount < 14) return null;
      return mapped.map((m) => m ?? { u: 0.5, v: 0.5, zRel: 0, visibility: 0 });
    };

    result.set(cal.id, {
      role: cal.id,
      timestampMs,
      fps: cal.id === 'c300_wide' ? 60 : 58,
      pose2D,
      poseWorld3D: body.map((p) => vSub(p, hipCenter)),
      leftHand2D: projectHand(leftHand),
      leftHandWorld3D: leftHand.map((p) => vSub(p, leftHand[0])),
      rightHand2D: projectHand(rightHand),
      rightHandWorld3D: rightHand.map((p) => vSub(p, rightHand[0])),
    });
  }

  return result;
}

function synthesizeProceduralHand(side: 'left' | 'right', wrist: Vec3, t: number): Vec3[] {
  const sign = side === 'right' ? 1 : -1;
  const yaw = Math.sin(t * 0.9) * 0.25 * sign;
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);

  const toWorld = (lx: number, ly: number, lz: number): Vec3 => {
    const rx = lx * cosY + lz * sinY;
    const rz = -lx * sinY + lz * cosY;
    return [wrist[0] + rx, wrist[1] + ly, wrist[2] + rz];
  };

  const pts: Vec3[] = new Array(21);
  pts[0] = wrist;

  // Periodic index pinch & sequential finger curl wave
  const pinchPhase = Math.max(0, Math.sin(t * 2.1));
  const pinchCurl = Math.pow(pinchPhase, 3); // Smooth periodic thumb-index pinch!

  const fingerSpecs = [
    { xOff: -0.024 * sign, len: [0.036, 0.024, 0.017], mcpY: 0.072, phase: 0.0, isIndex: true },
    { xOff: -0.007 * sign, len: [0.041, 0.027, 0.018], mcpY: 0.078, phase: 0.6, isIndex: false },
    { xOff: 0.010 * sign, len: [0.038, 0.025, 0.017], mcpY: 0.074, phase: 1.2, isIndex: false },
    { xOff: 0.026 * sign, len: [0.031, 0.020, 0.015], mcpY: 0.066, phase: 1.8, isIndex: false },
  ];

  // Thumb (1..4) curving inward to meet Index tip during pinchPhase
  const thumbInward = 0.018 + pinchCurl * 0.024;
  pts[1] = toWorld(-0.026 * sign, 0.024, -0.010);
  pts[2] = toWorld((-0.040 + pinchCurl * 0.012) * sign, 0.048, -0.022 - pinchCurl * 0.012);
  pts[3] = toWorld((-0.042 + thumbInward * 0.7) * sign, 0.068 - pinchCurl * 0.006, -0.036 - pinchCurl * 0.018);
  pts[4] = toWorld((-0.036 + thumbInward * 1.05) * sign, 0.084 - pinchCurl * 0.014, -0.048 - pinchCurl * 0.024);

  // Fingers 5..20 (Index, Middle, Ring, Pinky)
  fingerSpecs.forEach((spec, fIdx) => {
    const baseIdx = 5 + fIdx * 4;
    const waveCurl = (Math.sin(t * 1.6 - spec.phase) * 0.5 + 0.5) * 0.35;
    const curl = spec.isIndex ? Math.max(waveCurl * 0.3, pinchCurl * 0.88) : waveCurl;

    let curX = spec.xOff;
    let curY = spec.mcpY;
    let curZ = -0.015;
    pts[baseIdx] = toWorld(curX, curY, curZ); // MCP

    let pitch = 0.22 + curl * 0.85;
    for (let seg = 0; seg < 3; seg++) {
      const l = spec.len[seg];
      curY += Math.cos(pitch) * l;
      curZ -= Math.sin(pitch) * l;
      if (spec.isIndex && pinchCurl > 0.2) {
        curX = curX * (1 - pinchCurl * 0.08);
      }
      pts[baseIdx + 1 + seg] = toWorld(curX, curY, curZ);
      pitch += 0.16 + curl * 0.65;
    }
  });

  // When pinchCurl > 0.92, bring thumb tip (4) and index tip (8) smoothly within ~14mm pinch contact
  if (pinchCurl > 0.65) {
    const blend = (pinchCurl - 0.65) / 0.35;
    const mid: Vec3 = [
      (pts[4][0] + pts[8][0]) * 0.5,
      (pts[4][1] + pts[8][1]) * 0.5,
      (pts[4][2] + pts[8][2]) * 0.5,
    ];
    pts[4] = [
      pts[4][0] + (mid[0] - 0.004 * sign - pts[4][0]) * blend,
      pts[4][1] + (mid[1] - 0.003 - pts[4][1]) * blend,
      pts[4][2] + (mid[2] - pts[4][2]) * blend,
    ];
    pts[8] = [
      pts[8][0] + (mid[0] + 0.004 * sign - pts[8][0]) * blend,
      pts[8][1] + (mid[1] + 0.003 - pts[8][1]) * blend,
      pts[8][2] + (mid[2] - pts[8][2]) * blend,
    ];
  }

  return pts;
}
