import {
  qFromAxisAngle,
  qFromBasis,
  qIdentity,
  qInvert,
  qMul,
  qRotateVec,
  vCross,
  vDist,
  vDot,
  vLerp,
  vNorm,
  vSub,
} from '../math/vecQuat';
import {
  HandSkeletonBone,
  PinchMetrics,
  Quat,
  SolvedHand,
  STEAMVR_BONE_PARENTS,
  StudioTuningConfig,
  Vec3,
  VRBoneTransform,
} from '../types/vr';
import { QuatOneEuroFilter } from '../fusion/oneEuroFilter';

/**
 * Solves the 31-bone Valve OpenVR Hand Skeleton from 21 3D MediaPipe hand landmarks,
 * adhering to SteamVR's coordinate conventions:
 *  - Right-handed meters (+X right, +Y up, -Z forward)
 *  - Bind pose: fingers point along -Z; palm normal faces -X for right hand, +X for left hand.
 *  - Eliminates twist/roll singularities ("麻花指") via anatomical palm-plane stabilization.
 */
export class SteamVRHand31Solver {
  private boneRotFilters: QuatOneEuroFilter[] = Array.from(
    { length: HandSkeletonBone.eBone_Count },
    () => new QuatOneEuroFilter()
  );

  private prevPinchState = {
    index: false,
    middle: false,
    ring: false,
    pinky: false,
  };

  private pinchAnchorPos: Vec3 | null = null;

  // Primary click (thumb + middle by default) with exclusivity + hold debounce
  private clickCandidateSinceMs: number | null = null;
  private clickPressed = false;
  // Ring: tap = A button, hold + drag = joystick
  private ringDownMs: number | null = null;
  private ringMaxTravel = 0;
  private buttonAUntilMs = 0;

  constructor(private readonly side: 'left' | 'right') {}

  reset(): void {
    this.boneRotFilters.forEach((f) => f.reset());
    this.pinchAnchorPos = null;
    this.clickCandidateSinceMs = null;
    this.clickPressed = false;
    this.ringDownMs = null;
    this.ringMaxTravel = 0;
    this.buttonAUntilMs = 0;
  }

  solve(
    joints21: Vec3[] | null,
    activeCameras: number,
    cfg: StudioTuningConfig,
    timestampMs: number
  ): SolvedHand {
    if (!joints21 || joints21.length < 21) {
      this.pinchAnchorPos = null;
      this.clickCandidateSinceMs = null;
      this.clickPressed = false;
      this.ringDownMs = null;
      return this.buildUntrackedHand();
    }

    const wrist = joints21[0];
    const indexMcp = joints21[5];
    const middleMcp = joints21[9];
    const pinkyMcp = joints21[17];

    // 1. Compute anatomical palm frame
    // Forward direction along palm (wrist -> middle MCP) corresponds to SteamVR -Z (so +Z_bone = -forward)
    const palmForward = vNorm(vSub(middleMcp, wrist), [0, 0, -1]);
    const acrossIndexToPinky = vSub(pinkyMcp, indexMcp);

    // Palm inward normal (vector pointing out of the palm face):
    // For Right hand: palm faces -X in SteamVR bind pose; for Left hand: palm faces +X in SteamVR bind pose.
    const rawNormal =
      this.side === 'right'
        ? vNorm(vCross(palmForward, acrossIndexToPinky), [-1, 0, 0])
        : vNorm(vCross(acrossIndexToPinky, palmForward), [1, 0, 0]);

    // Build SteamVR bind-aligned Wrist world basis:
    // zAxis = -palmForward (since fingers point toward -Z in OpenVR Hand Skeleton)
    // xAxis = -palmNormal for Right hand (since right palm faces -X => +X is back-of-hand!),
    //         +palmNormal for Left hand (since left palm faces +X => +X is palm-inward!)
    const zWrist = vNorm(vSub([0, 0, 0], palmForward), [0, 0, 1]);
    const targetX = this.side === 'right' ? vSub([0, 0, 0], rawNormal) : rawNormal;
    const yWrist = vNorm(vCross(zWrist, targetX), [0, 1, 0]);
    const xWrist = vNorm(vCross(yWrist, zWrist), [1, 0, 0]);

    let wristWorldRot = qFromBasis(xWrist, yWrist, zWrist);
    if (Math.abs(cfg.wristPitchOffsetDeg) > 0.01) {
      const pitchQ = qFromAxisAngle([1, 0, 0], (cfg.wristPitchOffsetDeg * Math.PI) / 180);
      wristWorldRot = qMul(wristWorldRot, pitchQ);
    }

    // Controllerless hand Base Pose sits at the wrist
    const basePosition: Vec3 = [...wrist];
    const baseOrientation: Quat = wristWorldRot;

    // 2. Synthesize 31 world-space bone positions & anti-twist orientations
    const worldPos: Vec3[] = new Array(HandSkeletonBone.eBone_Count);
    const worldRot: Quat[] = new Array(HandSkeletonBone.eBone_Count);

    // 0: eBone_Root (locked to Base Pose)
    worldPos[HandSkeletonBone.eBone_Root] = [...basePosition];
    worldRot[HandSkeletonBone.eBone_Root] = [...baseOrientation];

    // 1: eBone_Wrist
    worldPos[HandSkeletonBone.eBone_Wrist] = [...wrist];
    worldRot[HandSkeletonBone.eBone_Wrist] = [...wristWorldRot];

    // Helper to compute anti-twist world quaternion for a finger segment pStart -> pEnd
    const solveBoneQuat = (
      pStart: Vec3,
      pEnd: Vec3,
      nextEnd: Vec3 | null,
      isThumb: boolean
    ): Quat => {
      const boneForward = vNorm(vSub(pEnd, pStart), palmForward);
      const zAxis = vSub([0, 0, 0], boneForward); // -Z points toward fingertip

      // Flexion hinge axis from consecutive phalanges, blended with anatomical palm plane to prevent candy-wrapper twist
      let refX = xWrist;
      if (isThumb) {
        // Thumb flexes roughly ~45 deg abducted relative to the palm plane
        const thumbTilt = qFromAxisAngle(
          palmForward,
          (this.side === 'right' ? -42 : 42) * (Math.PI / 180)
        );
        refX = qRotateVec(thumbTilt, xWrist);
      }

      if (nextEnd && cfg.antiTwistStrength < 0.99) {
        const nextDir = vNorm(vSub(nextEnd, pEnd), boneForward);
        const bendCross = vCross(boneForward, nextDir);
        const bendMag = Math.hypot(bendCross[0], bendCross[1], bendCross[2]);
        if (bendMag > 0.12) {
          // Ensure hinge axis aligns with dorsal/palmar polarity rather than flipping 180 deg on hyperextension
          const hingeUp =
            vDot(bendCross, yWrist) >= 0 ? vNorm(bendCross) : vNorm(vSub([0, 0, 0], bendCross));
          const dynamicX = vNorm(vCross(hingeUp, zAxis), refX);
          refX = vNorm(vLerp(dynamicX, refX, cfg.antiTwistStrength), refX);
        }
      }

      const yAxis = vNorm(vCross(zAxis, refX), yWrist);
      const orthoX = vNorm(vCross(yAxis, zAxis), refX);
      return qFromBasis(orthoX, yAxis, zAxis);
    };

    // 2..5: Thumb (CMC=1 -> MCP=2 -> IP=3 -> TIP=4)
    worldPos[HandSkeletonBone.eBone_Thumb0] = joints21[1];
    worldRot[HandSkeletonBone.eBone_Thumb0] = solveBoneQuat(joints21[1], joints21[2], joints21[3], true);

    worldPos[HandSkeletonBone.eBone_Thumb1] = joints21[2];
    worldRot[HandSkeletonBone.eBone_Thumb1] = solveBoneQuat(joints21[2], joints21[3], joints21[4], true);

    worldPos[HandSkeletonBone.eBone_Thumb2] = joints21[3];
    worldRot[HandSkeletonBone.eBone_Thumb2] = solveBoneQuat(joints21[3], joints21[4], null, true);

    worldPos[HandSkeletonBone.eBone_Thumb3] = joints21[4];
    worldRot[HandSkeletonBone.eBone_Thumb3] = worldRot[HandSkeletonBone.eBone_Thumb2];

    // 6..25: Four fingers (Index, Middle, Ring, Pinky) — each has 5 bones: Metacarpal (0), Prox (1), Mid (2), Dist (3), Tip (4)
    const fingerDefs = [
      { mpBase: 5, boneBase: HandSkeletonBone.eBone_IndexFinger0 },
      { mpBase: 9, boneBase: HandSkeletonBone.eBone_MiddleFinger0 },
      { mpBase: 13, boneBase: HandSkeletonBone.eBone_RingFinger0 },
      { mpBase: 17, boneBase: HandSkeletonBone.eBone_PinkyFinger0 },
    ];

    const metaRatio = Math.max(0.05, Math.min(0.55, cfg.metacarpalRatio));

    for (const f of fingerDefs) {
      const mcp = joints21[f.mpBase];
      const pip = joints21[f.mpBase + 1];
      const dip = joints21[f.mpBase + 2];
      const tip = joints21[f.mpBase + 3];

      // Finger0: Synthesized Metacarpal base interpolated between Wrist and MCP
      const metaStart = vLerp(wrist, mcp, metaRatio);
      worldPos[f.boneBase] = metaStart;
      worldRot[f.boneBase] = solveBoneQuat(metaStart, mcp, pip, false);

      // Finger1: Proximal (MCP -> PIP)
      worldPos[f.boneBase + 1] = mcp;
      worldRot[f.boneBase + 1] = solveBoneQuat(mcp, pip, dip, false);

      // Finger2: Intermediate (PIP -> DIP)
      worldPos[f.boneBase + 2] = pip;
      worldRot[f.boneBase + 2] = solveBoneQuat(pip, dip, tip, false);

      // Finger3: Distal (DIP -> TIP)
      worldPos[f.boneBase + 3] = dip;
      worldRot[f.boneBase + 3] = solveBoneQuat(dip, tip, null, false);

      // Finger4: Tip endpoint (unskinned convenience tip bone, inherits Distal world rotation => local Identity)
      worldPos[f.boneBase + 4] = tip;
      worldRot[f.boneBase + 4] = worldRot[f.boneBase + 3];
    }

    // 26..30: 5 Auxiliary IK Bones (copy world pose of last movable knuckle: Thumb2, Index3, Middle3, Ring3, Pinky3)
    const auxSources = [
      HandSkeletonBone.eBone_Thumb2,
      HandSkeletonBone.eBone_IndexFinger3,
      HandSkeletonBone.eBone_MiddleFinger3,
      HandSkeletonBone.eBone_RingFinger3,
      HandSkeletonBone.eBone_PinkyFinger3,
    ];
    auxSources.forEach((srcIdx, i) => {
      const auxIdx = HandSkeletonBone.eBone_Aux_Thumb + i;
      worldPos[auxIdx] = [...worldPos[srcIdx]];
      worldRot[auxIdx] = [...worldRot[srcIdx]];
    });

    // Apply temporal quaternion 1-Euro smoothing in world space before converting to Parent Space
    for (let b = 0; b < HandSkeletonBone.eBone_Count; b++) {
      worldRot[b] = this.boneRotFilters[b].filter(
        worldRot[b],
        timestampMs,
        cfg.filterMinCutoff * 1.15,
        cfg.filterBeta
      );
    }

    // 3. Convert all 31 bones into OpenVR Parent-Space VRBoneTransform_t
    const bones: VRBoneTransform[] = new Array(HandSkeletonBone.eBone_Count);
    for (let b = 0; b < HandSkeletonBone.eBone_Count; b++) {
      const parentIdx = STEAMVR_BONE_PARENTS[b];
      if (parentIdx < 0) {
        // eBone_Root is identity in Base Pose space
        bones[b] = {
          position: [0, 0, 0],
          orientation: qIdentity(),
          worldPosition: worldPos[b],
          worldOrientation: worldRot[b],
        };
      } else {
        const invParentRot = qInvert(worldRot[parentIdx]);
        const localPos = qRotateVec(invParentRot, vSub(worldPos[b], worldPos[parentIdx]));
        const localRot =
          b === HandSkeletonBone.eBone_Thumb3 ||
          b === HandSkeletonBone.eBone_IndexFinger4 ||
          b === HandSkeletonBone.eBone_MiddleFinger4 ||
          b === HandSkeletonBone.eBone_RingFinger4 ||
          b === HandSkeletonBone.eBone_PinkyFinger4
            ? qIdentity()
            : qMul(invParentRot, worldRot[b]);

        bones[b] = {
          position: localPos,
          orientation: localRot,
          worldPosition: worldPos[b],
          worldOrientation: worldRot[b],
        };
      }
    }

    // 4. Compute Pinch Distances (mm), Finger Curl (0..1), and Optional Pinch-Drag Virtual Joystick
    const pinch = this.computePinchAndGestures(joints21, palmForward, cfg, timestampMs);

    return {
      tracked: true,
      handedness: this.side,
      basePosition,
      baseOrientation,
      bones,
      rawJoints21: joints21,
      pinch,
      activeCameras,
    };
  }

  private computePinchAndGestures(
    j: Vec3[],
    palmForward: Vec3,
    cfg: StudioTuningConfig,
    nowMs: number
  ): PinchMetrics {
    const thumbTip = j[4];
    const indexMm = vDist(thumbTip, j[8]) * 1000;
    const middleMm = vDist(thumbTip, j[12]) * 1000;
    const ringMm = vDist(thumbTip, j[16]) * 1000;
    const pinkyMm = vDist(thumbTip, j[20]) * 1000;

    const updateHysteresis = (prev: boolean, distMm: number): boolean => {
      if (!prev && distMm <= cfg.pinchActivateMm) return true;
      if (prev && distMm >= cfg.pinchReleaseMm) return false;
      return prev;
    };

    this.prevPinchState.index = updateHysteresis(this.prevPinchState.index, indexMm);
    this.prevPinchState.middle = updateHysteresis(this.prevPinchState.middle, middleMm);
    this.prevPinchState.ring = updateHysteresis(this.prevPinchState.ring, ringMm);
    this.prevPinchState.pinky = updateHysteresis(this.prevPinchState.pinky, pinkyMm);

    // Normalized finger curl [0..1]
    const calcCurl = (mcp: Vec3, pip: Vec3, tip: Vec3): number => {
      const d1 = vNorm(vSub(pip, mcp), palmForward);
      const d2 = vNorm(vSub(tip, pip), palmForward);
      const cosAngle = Math.max(-1, Math.min(1, vDot(d1, d2)));
      return Math.max(0, Math.min(1, (1 - cosAngle) * 0.75));
    };

    const curlValues: [number, number, number, number, number] = [
      calcCurl(j[1], j[2], j[4]),
      calcCurl(j[5], j[6], j[8]),
      calcCurl(j[9], j[10], j[12]),
      calcCurl(j[13], j[14], j[16]),
      calcCurl(j[17], j[18], j[20]),
    ];

    // ---- Primary click: thumb + MIDDLE (default) ----
    // Index pinch is easy to trigger by accident (relaxed hand / pointing), so the click uses the
    // middle finger and is only accepted when it is clearly the finger touching the thumb.
    const useMiddle = cfg.clickPinchFinger !== 'index';
    const clickMm = useMiddle ? middleMm : indexMm;
    const otherMm = useMiddle ? indexMm : middleMm;
    const clickHyst = useMiddle ? this.prevPinchState.middle : this.prevPinchState.index;
    const exclusive = otherMm - clickMm >= cfg.clickExclusiveMarginMm;

    if (!this.clickPressed) {
      if (clickHyst && exclusive) {
        if (this.clickCandidateSinceMs === null) this.clickCandidateSinceMs = nowMs;
        if (nowMs - this.clickCandidateSinceMs >= cfg.clickHoldMs) this.clickPressed = true;
      } else {
        this.clickCandidateSinceMs = null;
      }
    } else if (!clickHyst) {
      // Release purely by hysteresis distance (no exclusivity needed) so drags don't stutter
      this.clickPressed = false;
      this.clickCandidateSinceMs = null;
    }

    // ---- Ring: short tap = A, hold + drag = joystick ----
    let joystickXY: [number, number] = [0, 0];
    if (this.prevPinchState.ring && !this.clickPressed) {
      if (this.ringDownMs === null || !this.pinchAnchorPos) {
        this.ringDownMs = nowMs;
        this.ringMaxTravel = 0;
        this.pinchAnchorPos = [...j[0]];
      } else {
        const dx = (j[0][0] - this.pinchAnchorPos[0]) / 0.12;
        const dz = -(j[0][2] - this.pinchAnchorPos[2]) / 0.12; // -Z forward => +Y joystick forward
        this.ringMaxTravel = Math.max(this.ringMaxTravel, Math.hypot(dx, dz));
        // 15% deadzone so a resting ring pinch never drifts the stick
        const mag = Math.hypot(dx, dz);
        if (mag > 0.15) {
          joystickXY = [Math.max(-1, Math.min(1, dx)), Math.max(-1, Math.min(1, dz))];
        }
      }
    } else {
      if (this.ringDownMs !== null) {
        const heldMs = nowMs - this.ringDownMs;
        if (heldMs < 350 && this.ringMaxTravel < 0.15) {
          this.buttonAUntilMs = nowMs + 120; // short pulse
        }
      }
      this.ringDownMs = null;
      this.pinchAnchorPos = null;
    }

    return {
      indexMm,
      middleMm,
      ringMm,
      pinkyMm,
      indexPinched: this.prevPinchState.index,
      middlePinched: this.prevPinchState.middle,
      ringPinched: this.prevPinchState.ring,
      pinkyPinched: this.prevPinchState.pinky,
      curlValues,
      joystickXY,
      clickPressed: this.clickPressed,
      buttonA: nowMs < this.buttonAUntilMs,
      buttonB: this.prevPinchState.pinky && !this.clickPressed,
    };
  }

  private buildUntrackedHand(): SolvedHand {
    const defaultPos: Vec3 = this.side === 'left' ? [-0.22, 1.0, -0.25] : [0.22, 1.0, -0.25];
    const emptyBones: VRBoneTransform[] = Array.from(
      { length: HandSkeletonBone.eBone_Count },
      () => ({
        position: [0, 0, 0],
        orientation: qIdentity(),
        worldPosition: defaultPos,
        worldOrientation: qIdentity(),
      })
    );
    return {
      tracked: false,
      handedness: this.side,
      basePosition: defaultPos,
      baseOrientation: qIdentity(),
      bones: emptyBones,
      rawJoints21: [],
      pinch: {
        indexMm: 99,
        middleMm: 99,
        ringMm: 99,
        pinkyMm: 99,
        indexPinched: false,
        middlePinched: false,
        ringPinched: false,
        pinkyPinched: false,
        curlValues: [0, 0, 0, 0, 0],
        joystickXY: [0, 0],
        clickPressed: false,
        buttonA: false,
        buttonB: false,
      },
      activeCameras: 0,
    };
  }
}
