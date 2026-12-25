import { qFromBasis, vCross, vLerp, vNorm, vSub } from '../math/vecQuat';
import {
  Quat,
  StudioTuningConfig,
  Vec3,
  VirtualTrackerPose,
} from '../types/vr';
import { QuatOneEuroFilter } from '../fusion/oneEuroFilter';

export class FullBodyTrackerSolver {
  private rotFilters = new Map<string, QuatOneEuroFilter>();

  private smoothQuat(role: string, q: Quat, ts: number, cfg: StudioTuningConfig): Quat {
    let f = this.rotFilters.get(role);
    if (!f) {
      f = new QuatOneEuroFilter();
      this.rotFilters.set(role, f);
    }
    return f.filter(q, ts, cfg.filterMinCutoff, cfg.filterBeta);
  }

  reset(): void {
    this.rotFilters.forEach((f) => f.reset());
  }

  /**
   * Solve rigid-body 6DoF poses (Position + Anatomically Orthogonal Quaternion)
   * for up to 7 SteamVR Virtual Vive Trackers + Head 6DoF translation for Trinus VR.
   */
  solve(
    body33: Vec3[],
    cfg: StudioTuningConfig,
    timestampMs: number
  ): { trackers: VirtualTrackerPose[]; head6DoF: Vec3 } {
    // Head center interpolated between left/right ears (7, 8) and nose (0)
    const earMid = vLerp(body33[7], body33[8], 0.5);
    const head6DoF = vLerp(earMid, body33[0], 0.35);

    // 1. Waist / Pelvis Tracker (23: Left Hip, 24: Right Hip, 11/12: Shoulders)
    const lHip = body33[23];
    const rHip = body33[24];
    const waistPos = vLerp(lHip, rHip, 0.5);
    const shoulderMid = vLerp(body33[11], body33[12], 0.5);

    const hipRight = vNorm(vSub(rHip, lHip), [1, 0, 0]);
    const spineUp = vNorm(vSub(shoulderMid, waistPos), [0, 1, 0]);
    const pelvisBack = vNorm(vCross(hipRight, spineUp), [0, 0, 1]); // +Z backward => -Z forward
    const orthoHipRight = vNorm(vCross(spineUp, pelvisBack), [1, 0, 0]);
    const waistQuat = this.smoothQuat(
      'Waist',
      qFromBasis(orthoHipRight, spineUp, pelvisBack),
      timestampMs,
      cfg
    );

    // 2. Left & Right Foot Trackers (Ankle 27/28, Heel 29/30, Toe 31/32, Knee 25/26)
    const solveFootQuat = (ankle: Vec3, heel: Vec3, toe: Vec3, knee: Vec3, role: string): Quat => {
      const footForward = vNorm(vSub(toe, heel), [0, 0, -1]);
      const footBack = vSub([0, 0, 0], footForward); // SteamVR -Z is forward
      const shinUp = vNorm(vSub(knee, ankle), [0, 1, 0]);
      const footRight = vNorm(vCross(shinUp, footBack), [1, 0, 0]);
      const footUp = vNorm(vCross(footBack, footRight), [0, 1, 0]);
      return this.smoothQuat(role, qFromBasis(footRight, footUp, footBack), timestampMs, cfg);
    };

    const leftFootQuat = solveFootQuat(body33[27], body33[29], body33[31], body33[25], 'LeftFoot');
    const rightFootQuat = solveFootQuat(body33[28], body33[30], body33[32], body33[26], 'RightFoot');

    // 3. Left & Right Knee Trackers (25, 26)
    const solveLimbQuat = (prox: Vec3, joint: Vec3, dist: Vec3, fallbackRight: Vec3, role: string): Quat => {
      const limbUp = vNorm(vSub(prox, dist), [0, 1, 0]);
      const bendCross = vCross(vSub(prox, joint), vSub(dist, joint));
      const rightAxis =
        Math.hypot(bendCross[0], bendCross[1], bendCross[2]) > 0.03
          ? vNorm(bendCross, fallbackRight)
          : fallbackRight;
      const backAxis = vNorm(vCross(rightAxis, limbUp), [0, 0, 1]);
      const orthoRight = vNorm(vCross(limbUp, backAxis), fallbackRight);
      return this.smoothQuat(role, qFromBasis(orthoRight, limbUp, backAxis), timestampMs, cfg);
    };

    const leftKneeQuat = solveLimbQuat(lHip, body33[25], body33[27], orthoHipRight, 'LeftKnee');
    const rightKneeQuat = solveLimbQuat(rHip, body33[26], body33[28], orthoHipRight, 'RightKnee');

    // 4. Left & Right Elbow Trackers (13, 14)
    const leftElbowQuat = solveLimbQuat(body33[11], body33[13], body33[15], [1, 0, 0], 'LeftElbow');
    const rightElbowQuat = solveLimbQuat(body33[12], body33[14], body33[16], [1, 0, 0], 'RightElbow');

    const enableElbows = cfg.fbtTrackerMode === '5_point' || cfg.fbtTrackerMode === '7_point';
    const enableKnees = cfg.fbtTrackerMode === '7_point';

    const trackers: VirtualTrackerPose[] = [
      {
        role: 'Waist',
        enabled: true,
        tracked: true,
        position: waistPos,
        orientation: waistQuat,
      },
      {
        role: 'LeftFoot',
        enabled: true,
        tracked: true,
        position: body33[27],
        orientation: leftFootQuat,
      },
      {
        role: 'RightFoot',
        enabled: true,
        tracked: true,
        position: body33[28],
        orientation: rightFootQuat,
      },
      {
        role: 'LeftElbow',
        enabled: enableElbows,
        tracked: enableElbows,
        position: body33[13],
        orientation: leftElbowQuat,
      },
      {
        role: 'RightElbow',
        enabled: enableElbows,
        tracked: enableElbows,
        position: body33[14],
        orientation: rightElbowQuat,
      },
      {
        role: 'LeftKnee',
        enabled: enableKnees,
        tracked: enableKnees,
        position: body33[25],
        orientation: leftKneeQuat,
      },
      {
        role: 'RightKnee',
        enabled: enableKnees,
        tracked: enableKnees,
        position: body33[26],
        orientation: rightKneeQuat,
      },
    ];

    return { trackers, head6DoF };
  }
}
