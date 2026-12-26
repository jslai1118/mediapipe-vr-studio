export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number]; // [x, y, z, w]

export type CameraRole = 'c300_wide' | 'phone_ultrawide' | 'phone_main';

export interface Landmark2D {
  u: number; // normalized [0..1]
  v: number; // normalized [0..1]
  zRel: number; // MediaPipe relative z
  visibility: number; // [0..1]
}

export interface CameraCalibration {
  id: CameraRole;
  label: string;
  fovDiagDeg: number;
  width: number;
  height: number;
  focalWeight: number; // e.g., 1.0 for UW/C300, 2.0 for Phone Main foveated hand lens
  position: Vec3; // Camera center in SteamVR meters (+X right, +Y up, -Z forward from player origin)
  lookAt: Vec3; // Target point in room space
  active: boolean;
}

export interface CameraObservation {
  role: CameraRole;
  timestampMs: number;
  fps: number;
  mount?: 'headset' | 'desk';
  fovDiagDeg?: number;
  pose2D: Landmark2D[] | null; // 33 MediaPipe Pose landmarks
  poseWorld3D: Vec3[] | null; // 33 MediaPipe World landmarks (meters, hip-centered)
  leftHand2D: Landmark2D[] | null; // 21 MediaPipe Hand landmarks
  leftHandWorld3D: Vec3[] | null;
  rightHand2D: Landmark2D[] | null; // 21 MediaPipe Hand landmarks
  rightHandWorld3D: Vec3[] | null;
}

/**
 * Authoritative Valve OpenVR 31-Bone Hand Skeleton indices
 * Reference: https://github.com/ValveSoftware/openvr/wiki/Hand-Skeleton
 */
export enum HandSkeletonBone {
  eBone_Root = 0,
  eBone_Wrist = 1,
  eBone_Thumb0 = 2,
  eBone_Thumb1 = 3,
  eBone_Thumb2 = 4,
  eBone_Thumb3 = 5,
  eBone_IndexFinger0 = 6,
  eBone_IndexFinger1 = 7,
  eBone_IndexFinger2 = 8,
  eBone_IndexFinger3 = 9,
  eBone_IndexFinger4 = 10,
  eBone_MiddleFinger0 = 11,
  eBone_MiddleFinger1 = 12,
  eBone_MiddleFinger2 = 13,
  eBone_MiddleFinger3 = 14,
  eBone_MiddleFinger4 = 15,
  eBone_RingFinger0 = 16,
  eBone_RingFinger1 = 17,
  eBone_RingFinger2 = 18,
  eBone_RingFinger3 = 19,
  eBone_RingFinger4 = 20,
  eBone_PinkyFinger0 = 21,
  eBone_PinkyFinger1 = 22,
  eBone_PinkyFinger2 = 23,
  eBone_PinkyFinger3 = 24,
  eBone_PinkyFinger4 = 25,
  eBone_Aux_Thumb = 26,
  eBone_Aux_IndexFinger = 27,
  eBone_Aux_MiddleFinger = 28,
  eBone_Aux_RingFinger = 29,
  eBone_Aux_PinkyFinger = 30,
  eBone_Count = 31,
}

export const STEAMVR_BONE_NAMES: string[] = [
  'Root',
  'Wrist',
  'Thumb0 (CMC)',
  'Thumb1 (MCP)',
  'Thumb2 (IP)',
  'Thumb3 (Tip)',
  'Index0 (Meta)',
  'Index1 (Prox)',
  'Index2 (Mid)',
  'Index3 (Dist)',
  'Index4 (Tip)',
  'Middle0 (Meta)',
  'Middle1 (Prox)',
  'Middle2 (Mid)',
  'Middle3 (Dist)',
  'Middle4 (Tip)',
  'Ring0 (Meta)',
  'Ring1 (Prox)',
  'Ring2 (Mid)',
  'Ring3 (Dist)',
  'Ring4 (Tip)',
  'Pinky0 (Meta)',
  'Pinky1 (Prox)',
  'Pinky2 (Mid)',
  'Pinky3 (Dist)',
  'Pinky4 (Tip)',
  'Aux_Thumb',
  'Aux_Index',
  'Aux_Middle',
  'Aux_Ring',
  'Aux_Pinky',
];

export const STEAMVR_BONE_PARENTS: number[] = [
  -1, // 0: Root
  0,  // 1: Wrist
  1, 2, 3, 4,       // 2..5: Thumb
  1, 6, 7, 8, 9,    // 6..10: Index
  1, 11, 12, 13, 14,// 11..15: Middle
  1, 16, 17, 18, 19,// 16..20: Ring
  1, 21, 22, 23, 24,// 21..25: Pinky
  0, 0, 0, 0, 0,    // 26..30: Aux bones (children of Root!)
];

export interface VRBoneTransform {
  position: Vec3; // Parent-space [x, y, z] in meters
  orientation: Quat; // Parent-space [x, y, z, w]
  worldPosition: Vec3; // World-space [x, y, z] for 3D visualization
  worldOrientation: Quat;
}

export interface PinchMetrics {
  indexMm: number;  // Thumb tip (4) to Index tip (8) in mm
  middleMm: number; // Thumb tip (4) to Middle tip (12) in mm
  ringMm: number;   // Thumb tip (4) to Ring tip (16) in mm
  pinkyMm: number;  // Thumb tip (4) to Pinky tip (20) in mm
  indexPinched: boolean;
  middlePinched: boolean;
  ringPinched: boolean;
  pinkyPinched: boolean;
  curlValues: [number, number, number, number, number]; // [thumb..pinky] 0..1
  joystickXY: [number, number]; // Optional pinch-drag locomotion vector [-1..1]
  // Discrete button outputs (anti-false-trigger gated)
  clickPressed: boolean; // Primary button (trigger click) — default thumb + MIDDLE pinch
  buttonA: boolean; // Ring tap (short pinch, no drag)
  buttonB: boolean; // Pinky pinch
}

export interface SolvedHand {
  tracked: boolean;
  handedness: 'left' | 'right';
  basePosition: Vec3; // Controllerless hand base pose in SteamVR space
  baseOrientation: Quat;
  bones: VRBoneTransform[]; // Exactly 31 bones
  rawJoints21: Vec3[]; // Fused 21 3D points in SteamVR space
  pinch: PinchMetrics;
  activeCameras: number; // How many cameras contributed (1, 2, or 3)
}

export type FBTTrackerRole =
  | 'Waist'
  | 'LeftFoot'
  | 'RightFoot'
  | 'LeftKnee'
  | 'RightKnee'
  | 'LeftElbow'
  | 'RightElbow';

export interface VirtualTrackerPose {
  role: FBTTrackerRole;
  enabled: boolean;
  tracked: boolean;
  position: Vec3;
  orientation: Quat;
}

export interface SolvedVRFrame {
  sequence: number;
  timestampMs: number;
  bodyJoints33: Vec3[]; // Fused 33 3D body points in SteamVR world space
  headPosition6DoF: Vec3; // For optional Trinus FreePIE 6DoF head translation
  leftHand: SolvedHand;
  rightHand: SolvedHand;
  trackers: VirtualTrackerPose[]; // 7 FBT trackers
  handsHeadRelative?: boolean; // true when hand base poses are in HMD space (phone-in-headset cameras)
}

export interface StudioTuningConfig {
  // Input Mode
  sourceMode: 'simulator' | 'live_camera';
  selectedWebcamId: string;
  webcamResolution: '1280x720' | '1920x1080';
  phoneRelayUrl: string; // e.g., ws://127.0.0.1:8766

  // 1-Euro Filter & Latency Compensation
  filterMinCutoff: number; // Hz (default 1.35)
  filterBeta: number; // Speed coefficient (default 0.04)
  predictionMs: number; // 0..25ms linear pose extrapolation

  // 3-Camera Heterogeneous Fusion
  phoneMainFocalWeight: number; // Default 2.2x weight for narrow high-PPD hand lens
  baselineMeters: number; // Horizontal separation between Anker C300 & Phone (default 0.70m)
  cameraDistanceMeters: number; // Player distance from desk (default 1.75m)
  playerHeightMeters: number; // Standing calibration scale (default 1.72m)
  originOffsetY: number; // Floor offset meters

  // 31-Bone Hand Kinematics
  metacarpalRatio: number; // Default 0.25 (interpolation from wrist to MCP)
  antiTwistStrength: number; // 0..1 palm normal plane stabilization (default 0.85)
  pinchActivateMm: number; // Default 24mm
  pinchReleaseMm: number; // Hysteresis release default 34mm
  wristPitchOffsetDeg: number;

  // Pinch Buttons (default: thumb + middle = primary click, avoids index-pinch false triggers)
  clickPinchFinger: 'middle' | 'index';
  pinchButtonsInSkeletalMode: boolean; // Emit click / A / B / joystick even in pure skeletal mode
  clickExclusiveMarginMm: number; // Chosen finger must be this much closer to thumb than the other finger
  clickHoldMs: number; // Debounce: pinch must hold this long before press fires

  // SteamVR & Trinus Output Mode
  steamvrWsUrl: string; // Default ws://127.0.0.1:8765
  handTrackingMode: 'pure_skeletal_full' | 'legacy_controller_emulation';
  handSource: 'auto' | 'external_cameras' | 'hmd_phone'; // hmd_phone = phone-in-headset egocentric hands
  fbtTrackerMode: '3_point' | '5_point' | '7_point';
  enableTrinusHead6DoF: boolean;
}
