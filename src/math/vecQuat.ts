import { Quat, Vec3 } from '../types/vr';

export function vAdd(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function vSub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function vScale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function vLerp(a: Vec3, b: Vec3, t: number): Vec3 {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

export function vDot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function vCross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function vLen(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

export function vDist(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

export function vNorm(a: Vec3, fallback: Vec3 = [0, 0, -1]): Vec3 {
  const l = Math.hypot(a[0], a[1], a[2]);
  if (l < 1e-7) return fallback;
  return [a[0] / l, a[1] / l, a[2] / l];
}

export function qIdentity(): Quat {
  return [0, 0, 0, 1];
}

export function qNormalize(q: Quat): Quat {
  const l = Math.hypot(q[0], q[1], q[2], q[3]);
  if (l < 1e-8) return [0, 0, 0, 1];
  return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}

export function qInvert(q: Quat): Quat {
  const n = qNormalize(q);
  return [-n[0], -n[1], -n[2], n[3]];
}

export function qMul(a: Quat, b: Quat): Quat {
  const [ax, ay, az, aw] = a;
  const [bx, by, bz, bw] = b;
  return qNormalize([
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ]);
}

export function qRotateVec(q: Quat, v: Vec3): Vec3 {
  const [qx, qy, qz, qw] = q;
  const uv = vCross([qx, qy, qz], v);
  const uuv = vCross([qx, qy, qz], uv);
  return vAdd(v, vAdd(vScale(uv, 2 * qw), vScale(uuv, 2)));
}

export function qFromAxisAngle(axis: Vec3, rad: number): Quat {
  const n = vNorm(axis, [1, 0, 0]);
  const half = rad * 0.5;
  const s = Math.sin(half);
  return qNormalize([n[0] * s, n[1] * s, n[2] * s, Math.cos(half)]);
}

/**
 * Convert orthonormal 3x3 basis columns (right=+X, up=+Y, back=+Z) into a Quaternion [x, y, z, w].
 */
export function qFromBasis(xAxis: Vec3, yAxis: Vec3, zAxis: Vec3): Quat {
  const m00 = xAxis[0], m01 = yAxis[0], m02 = zAxis[0];
  const m10 = xAxis[1], m11 = yAxis[1], m12 = zAxis[1];
  const m20 = xAxis[2], m21 = yAxis[2], m22 = zAxis[2];

  const trace = m00 + m11 + m22;
  let x = 0, y = 0, z = 0, w = 1;

  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1.0);
    w = 0.25 / s;
    x = (m21 - m12) * s;
    y = (m02 - m20) * s;
    z = (m10 - m01) * s;
  } else if (m00 > m11 && m00 > m22) {
    const s = 2.0 * Math.sqrt(1.0 + m00 - m11 - m22);
    w = (m21 - m12) / s;
    x = 0.25 * s;
    y = (m01 + m10) / s;
    z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = 2.0 * Math.sqrt(1.0 + m11 - m00 - m22);
    w = (m02 - m20) / s;
    x = (m01 + m10) / s;
    y = 0.25 * s;
    z = (m12 + m21) / s;
  } else {
    const s = 2.0 * Math.sqrt(1.0 + m22 - m00 - m11);
    w = (m10 - m01) / s;
    x = (m02 + m20) / s;
    y = (m12 + m21) / s;
    z = 0.25 * s;
  }

  return qNormalize([x, y, z, w]);
}

export function qSlerp(a: Quat, b: Quat, t: number): Quat {
  let bx = b[0], by = b[1], bz = b[2], bw = b[3];
  let cosHalfTheta = a[0] * bx + a[1] * by + a[2] * bz + a[3] * bw;

  if (cosHalfTheta < 0) {
    bx = -bx;
    by = -by;
    bz = -bz;
    bw = -bw;
    cosHalfTheta = -cosHalfTheta;
  }

  if (cosHalfTheta >= 0.9995) {
    return qNormalize([
      a[0] + (bx - a[0]) * t,
      a[1] + (by - a[1]) * t,
      a[2] + (bz - a[2]) * t,
      a[3] + (bw - a[3]) * t,
    ]);
  }

  const halfTheta = Math.acos(Math.min(1, Math.max(-1, cosHalfTheta)));
  const sinHalfTheta = Math.sqrt(1.0 - cosHalfTheta * cosHalfTheta);
  const ratioA = Math.sin((1 - t) * halfTheta) / sinHalfTheta;
  const ratioB = Math.sin(t * halfTheta) / sinHalfTheta;

  return qNormalize([
    a[0] * ratioA + bx * ratioB,
    a[1] * ratioA + by * ratioB,
    a[2] * ratioA + bz * ratioB,
    a[3] * ratioA + bw * ratioB,
  ]);
}

export interface Ray3D {
  origin: Vec3;
  dir: Vec3; // unit vector
  weight: number;
}

/**
 * Solve weighted N-view 3D ray intersection minimizing sum_i w_i^2 ||(I - d_i d_i^T)(X - C_i)||^2.
 * Supports 2-view (C300 + Phone UW) and 3-view (C300 + Phone UW + Phone Main Foveated) seamlessly.
 */
export function triangulateWeightedRays(rays: Ray3D[]): Vec3 | null {
  if (rays.length < 2) return null;

  let a00 = 0, a01 = 0, a02 = 0;
  let a11 = 0, a12 = 0, a22 = 0;
  let b0 = 0, b1 = 0, b2 = 0;

  for (const r of rays) {
    const w2 = r.weight * r.weight;
    const [dx, dy, dz] = r.dir;
    const [cx, cy, cz] = r.origin;

    const m00 = (1 - dx * dx) * w2;
    const m01 = (-dx * dy) * w2;
    const m02 = (-dx * dz) * w2;
    const m11 = (1 - dy * dy) * w2;
    const m12 = (-dy * dz) * w2;
    const m22 = (1 - dz * dz) * w2;

    a00 += m00;
    a01 += m01;
    a02 += m02;
    a11 += m11;
    a12 += m12;
    a22 += m22;

    b0 += m00 * cx + m01 * cy + m02 * cz;
    b1 += m01 * cx + m11 * cy + m12 * cz;
    b2 += m02 * cx + m12 * cy + m22 * cz;
  }

  // Solve symmetric 3x3 linear system A * X = b via Cramer's rule
  const c00 = a11 * a22 - a12 * a12;
  const c01 = -(a01 * a22 - a12 * a02);
  const c02 = a01 * a12 - a11 * a02;
  const c11 = a00 * a22 - a02 * a02;
  const c12 = -(a00 * a12 - a01 * a02);
  const c22 = a00 * a11 - a01 * a01;

  const det = a00 * c00 + a01 * c01 + a02 * c02;
  if (Math.abs(det) < 1e-8) return null;

  const invDet = 1.0 / det;
  return [
    (c00 * b0 + c01 * b1 + c02 * b2) * invDet,
    (c01 * b0 + c11 * b1 + c12 * b2) * invDet,
    (c02 * b0 + c12 * b1 + c22 * b2) * invDet,
  ];
}
