import {
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
} from '@mediapipe/tasks-vision';
import { CameraObservation, CameraRole, Landmark2D, Vec3 } from '../types/vr';

const WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/wasm';
const POSE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task';
const HAND_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

export class MediaPipeWebVisionEngine {
  private poseLandmarker: PoseLandmarker | null = null;
  private handLandmarker: HandLandmarker | null = null;
  private delegateUsed: 'GPU' | 'CPU' | 'NONE' = 'NONE';
  private initPromise: Promise<void> | null = null;
  private lastVideoTime = -1;
  private fpsTracker = { lastTs: 0, fps: 60 };

  private phoneWs: WebSocket | null = null;
  private remotePhoneObs = new Map<CameraRole, CameraObservation>();

  get activeDelegate(): string {
    return this.delegateUsed;
  }

  async initialize(): Promise<void> {
    if (this.poseLandmarker && this.handLandmarker) return;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(WASM_CDN);

      const loadWithDelegate = async (delegate: 'GPU' | 'CPU') => {
        const pose = await PoseLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: POSE_MODEL_URL,
            delegate,
          },
          runningMode: 'VIDEO',
          numPoses: 1,
          minPoseDetectionConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });

        const hand = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: HAND_MODEL_URL,
            delegate,
          },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });

        this.poseLandmarker = pose;
        this.handLandmarker = hand;
        this.delegateUsed = delegate;
      };

      try {
        await loadWithDelegate('GPU');
      } catch (gpuErr) {
        console.warn('WebGPU/WebGL delegate unavailable, falling back to WASM CPU:', gpuErr);
        await loadWithDelegate('CPU');
      }
    })();

    return this.initPromise;
  }

  /**
   * Connect to the local phone dual-camera relay (ws://127.0.0.1:8766)
   * which forwards simultaneous Ultra-Wide + Main lens 2D landmarks from the Android Camera2 app.
   */
  connectPhoneDualCamRelay(wsUrl: string): void {
    this.disconnectPhoneDualCamRelay();
    if (!wsUrl) return;

    try {
      const ws = new WebSocket(wsUrl);
      ws.onmessage = (ev) => {
        try {
          const payload = JSON.parse(String(ev.data));
          if (payload.role === 'phone_ultrawide' || payload.role === 'phone_main') {
            const mount: 'headset' | 'desk' = payload.mount === 'desk' ? 'desk' : 'headset';
            const parse2D = (arr: unknown): Landmark2D[] | null => {
              if (!Array.isArray(arr)) return null;
              return arr.map((item: any) =>
                Array.isArray(item)
                  ? { u: Number(item[0]), v: Number(item[1]), zRel: Number(item[2] ?? 0), visibility: Number(item[3] ?? 0.96) }
                  : { u: Number(item.u), v: Number(item.v), zRel: Number(item.zRel ?? 0), visibility: Number(item.visibility ?? 0.96) }
              );
            };
            const parseWorld3D = (arr: unknown): Vec3[] | null => {
              if (!Array.isArray(arr)) return null;
              // MediaPipe world coords: +X right, +Y down, +Z away from camera
              // Headset rear cam looks -Z (HMD space): [+x, -y, -z] (proper SO(3) rotation)
              // Desk cam facing user (+Z SteamVR): [-x, -y, +z] (proper SO(3) rotation)
              return arr.map((item: any) => {
                const x = Number(Array.isArray(item) ? item[0] : item.x);
                const y = Number(Array.isArray(item) ? item[1] : item.y);
                const z = Number(Array.isArray(item) ? item[2] : item.z);
                return mount === 'headset' ? [x, -y, -z] : [-x, -y, z];
              });
            };
            this.remotePhoneObs.set(payload.role, {
              role: payload.role,
              timestampMs: performance.now(),
              fps: payload.fps ?? 30,
              mount,
              fovDiagDeg: typeof payload.fovDiagDeg === 'number' ? payload.fovDiagDeg : undefined,
              pose2D: parse2D(payload.pose2D),
              poseWorld3D: parseWorld3D(payload.poseWorld3D),
              leftHand2D: parse2D(payload.leftHand2D),
              leftHandWorld3D: parseWorld3D(payload.leftHandWorld3D),
              rightHand2D: parse2D(payload.rightHand2D),
              rightHandWorld3D: parseWorld3D(payload.rightHandWorld3D),
            });
          }
        } catch {
          // Ignore malformed frame
        }
      };
      this.phoneWs = ws;
    } catch {
      this.phoneWs = null;
    }
  }

  disconnectPhoneDualCamRelay(): void {
    if (this.phoneWs) {
      this.phoneWs.close();
      this.phoneWs = null;
    }
    this.remotePhoneObs.clear();
  }

  getPhoneRelayState(): 'connected' | 'connecting' | 'disconnected' {
    if (!this.phoneWs) return 'disconnected';
    if (this.phoneWs.readyState === WebSocket.OPEN) return 'connected';
    if (this.phoneWs.readyState === WebSocket.CONNECTING) return 'connecting';
    return 'disconnected';
  }

  /**
   * Process live video frame from Anker PowerConf C300 and merge with any active phone dual-cam observations.
   */
  detectLiveFrame(
    video: HTMLVideoElement,
    timestampMs: number
  ): Map<CameraRole, CameraObservation> | null {
    if (!this.poseLandmarker || !this.handLandmarker) return null;
    if (video.readyState < 2 || video.videoWidth === 0) return null;

    if (video.currentTime === this.lastVideoTime) {
      return null;
    }
    this.lastVideoTime = video.currentTime;

    if (this.fpsTracker.lastTs > 0) {
      const dt = Math.max(1, timestampMs - this.fpsTracker.lastTs);
      this.fpsTracker.fps = this.fpsTracker.fps * 0.88 + (1000 / dt) * 0.12;
    }
    this.fpsTracker.lastTs = timestampMs;

    const poseResult = this.poseLandmarker.detectForVideo(video, timestampMs);
    const handResult = this.handLandmarker.detectForVideo(video, timestampMs);

    let pose2D: Landmark2D[] | null = null;
    let poseWorld3D: Vec3[] | null = null;

    if (poseResult.landmarks && poseResult.landmarks.length > 0) {
      pose2D = poseResult.landmarks[0].map((lm) => ({
        u: lm.x,
        v: lm.y,
        zRel: lm.z,
        visibility: lm.visibility ?? 0.9,
      }));
    }

    if (poseResult.worldLandmarks && poseResult.worldLandmarks.length > 0) {
      poseWorld3D = poseResult.worldLandmarks[0].map((lm) => [
        -lm.x, // Mirror camera X to player SteamVR +X right
        -lm.y, // MediaPipe world +Y is down -> SteamVR +Y is up
        lm.z,
      ]);
    }

    let leftHand2D: Landmark2D[] | null = null;
    let leftHandWorld3D: Vec3[] | null = null;
    let rightHand2D: Landmark2D[] | null = null;
    let rightHandWorld3D: Vec3[] | null = null;

    if (handResult.landmarks && handResult.handednesses) {
      for (let h = 0; h < handResult.landmarks.length; h++) {
        const rawCategory = handResult.handednesses[h]?.[0]?.categoryName ?? 'Right';
        // Front-facing unmirrored webcam: MediaPipe handedness assumes selfie-mirrored image by default,
        // so "Left" in unmirrored front webcam corresponds to the user's physical Right hand unless mirrored.
        const isLeft = rawCategory.toLowerCase() === 'right';

        const lms2d: Landmark2D[] = handResult.landmarks[h].map((lm) => ({
          u: lm.x,
          v: lm.y,
          zRel: lm.z,
          visibility: 0.95,
        }));

        const lmsWorld: Vec3[] | null = handResult.worldLandmarks?.[h]
          ? handResult.worldLandmarks[h].map((lm) => [-lm.x, -lm.y, lm.z])
          : null;

        if (isLeft) {
          leftHand2D = lms2d;
          leftHandWorld3D = lmsWorld;
        } else {
          rightHand2D = lms2d;
          rightHandWorld3D = lmsWorld;
        }
      }
    }

    const map = new Map<CameraRole, CameraObservation>();
    map.set('c300_wide', {
      role: 'c300_wide',
      timestampMs,
      fps: Math.round(this.fpsTracker.fps),
      pose2D,
      poseWorld3D,
      leftHand2D,
      leftHandWorld3D,
      rightHand2D,
      rightHandWorld3D,
    });

    // Merge fresh observations (<180ms old) from Phone Ultra-Wide and Phone Main
    for (const [role, obs] of this.remotePhoneObs.entries()) {
      if (timestampMs - obs.timestampMs < 180) {
        map.set(role, obs);
      }
    }

    return map;
  }

  /** Returns fresh phone observations even when no PC webcam is active (headset-only hand tracking). */
  getFreshPhoneObservations(timestampMs: number): Map<CameraRole, CameraObservation> {
    const map = new Map<CameraRole, CameraObservation>();
    for (const [role, obs] of this.remotePhoneObs.entries()) {
      if (timestampMs - obs.timestampMs < 250) {
        map.set(role, obs);
      }
    }
    return map;
  }
}
