import { qSlerp, vAdd, vScale, vSub } from '../math/vecQuat';
import { Quat, Vec3 } from '../types/vr';

function smoothingFactor(te: number, cutoff: number): number {
  const r = 2 * Math.PI * cutoff * te;
  return r / (r + 1);
}

class ScalarOneEuro {
  private xPrev: number | null = null;
  private dxPrev = 0;
  private tPrev: number | null = null;

  reset(): void {
    this.xPrev = null;
    this.dxPrev = 0;
    this.tPrev = null;
  }

  filter(
    x: number,
    tSec: number,
    minCutoff: number,
    beta: number,
    predictionSec: number,
    dCutoff = 1.0
  ): number {
    if (this.tPrev === null || this.xPrev === null) {
      this.xPrev = x;
      this.tPrev = tSec;
      return x;
    }

    const te = Math.max(1e-4, Math.min(0.1, tSec - this.tPrev));
    const aD = smoothingFactor(te, dCutoff);
    const dx = (x - this.xPrev) / te;
    const dxHat = aD * dx + (1 - aD) * this.dxPrev;

    const cutoff = minCutoff + beta * Math.abs(dxHat);
    const a = smoothingFactor(te, cutoff);
    const xHat = a * x + (1 - a) * this.xPrev;

    this.xPrev = xHat;
    this.dxPrev = dxHat;
    this.tPrev = tSec;

    return xHat + dxHat * predictionSec;
  }
}

export class Vec3OneEuroFilter {
  private fx = new ScalarOneEuro();
  private fy = new ScalarOneEuro();
  private fz = new ScalarOneEuro();

  reset(): void {
    this.fx.reset();
    this.fy.reset();
    this.fz.reset();
  }

  filter(
    v: Vec3,
    timestampMs: number,
    minCutoff: number,
    beta: number,
    predictionMs = 0
  ): Vec3 {
    const tSec = timestampMs * 0.001;
    const predSec = Math.max(0, Math.min(0.035, predictionMs * 0.001));
    return [
      this.fx.filter(v[0], tSec, minCutoff, beta, predSec),
      this.fy.filter(v[1], tSec, minCutoff, beta, predSec),
      this.fz.filter(v[2], tSec, minCutoff, beta, predSec),
    ];
  }
}

export class QuatOneEuroFilter {
  private qPrev: Quat | null = null;
  private tPrev: number | null = null;
  private speedPrev = 0;

  reset(): void {
    this.qPrev = null;
    this.tPrev = null;
    this.speedPrev = 0;
  }

  filter(q: Quat, timestampMs: number, minCutoff: number, beta: number): Quat {
    const tSec = timestampMs * 0.001;
    if (!this.qPrev || this.tPrev === null) {
      this.qPrev = q;
      this.tPrev = tSec;
      return q;
    }

    const te = Math.max(1e-4, Math.min(0.1, tSec - this.tPrev));
    const dot = Math.min(
      1,
      Math.abs(
        this.qPrev[0] * q[0] +
          this.qPrev[1] * q[1] +
          this.qPrev[2] * q[2] +
          this.qPrev[3] * q[3]
      )
    );
    const angle = 2 * Math.acos(dot);
    const angularSpeed = angle / te;

    const aD = smoothingFactor(te, 1.0);
    const speedHat = aD * angularSpeed + (1 - aD) * this.speedPrev;
    const cutoff = minCutoff + beta * speedHat;
    const alpha = smoothingFactor(te, cutoff);

    const filtered = qSlerp(this.qPrev, q, alpha);
    this.qPrev = filtered;
    this.tPrev = tSec;
    this.speedPrev = speedHat;
    return filtered;
  }
}

export function clampSegmentLength(parent: Vec3, child: Vec3, minLen: number, maxLen: number): Vec3 {
  const diff = vSub(child, parent);
  const len = Math.hypot(diff[0], diff[1], diff[2]);
  if (len < 1e-5) return child;
  const target = Math.max(minLen, Math.min(maxLen, len));
  return vAdd(parent, vScale(diff, target / len));
}
