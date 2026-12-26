import { SolvedHand, SolvedVRFrame, StudioTuningConfig } from '../types/vr';

/**
 * Fixed-layout 2092-byte binary telemetry packet shared across:
 *   1. AI Studio Web App (TypeScript ArrayBuffer over ws://127.0.0.1:8765)
 *   2. Windows Local Relay (Python mmap Local\MediaPipeVRSharedState + FreePieIO)
 *   3. SteamVR Native Driver (C++17 SharedVRPacket struct)
 *
 * Byte layout:
 *   [0..3]    uint32 magic    = 0x56524D50 ("MPVR" little-endian)
 *   [4..7]    uint32 version  = 1
 *   [8..11]   uint32 sequence
 *   [12..15]  uint32 flags    (bit0: leftTracked, bit1: rightTracked, bit2: legacyEmulation, bit3: trinusHead6DoF,
 *                              bit4: handsHeadRelative (phone-in-HMD), bit5: pinchButtons in skeletal mode)
 *   [16..2091] float32[519]:
 *     - [0..2]     head6DoF (x, y, z)
 *     - [3..232]   leftHand (basePos[3], baseQuat[4], bones31 * (pos[3]+quat[4])[217], legacyInputs[6])
 *     - [233..462] rightHand (230 floats)
 *     - [463..518] trackers7 * (enabledFlag[1], pos[3], quat[4])[56]
 */
export const PACKET_MAGIC = 0x56524d50;
export const PACKET_VERSION = 1;
export const PACKET_FLOAT_COUNT = 519;
export const PACKET_BYTE_LENGTH = 16 + PACKET_FLOAT_COUNT * 4; // 2092 bytes

export function serializeVRFrameToBinary(
  frame: SolvedVRFrame,
  cfg: StudioTuningConfig
): ArrayBuffer {
  const buffer = new ArrayBuffer(PACKET_BYTE_LENGTH);
  const view = new DataView(buffer);

  let flags = 0;
  const legacy = cfg.handTrackingMode === 'legacy_controller_emulation';
  if (frame.leftHand.tracked) flags |= 1 << 0;
  if (frame.rightHand.tracked) flags |= 1 << 1;
  if (cfg.handTrackingMode === 'legacy_controller_emulation') flags |= 1 << 2;
  if (cfg.enableTrinusHead6DoF) flags |= 1 << 3;
  if (frame.handsHeadRelative) flags |= 1 << 4;
  if (cfg.pinchButtonsInSkeletalMode) flags |= 1 << 5;

  view.setUint32(0, PACKET_MAGIC, true);
  view.setUint32(4, PACKET_VERSION, true);
  view.setUint32(8, frame.sequence >>> 0, true);
  view.setUint32(12, flags >>> 0, true);

  const floats = new Float32Array(buffer, 16, PACKET_FLOAT_COUNT);
  let offset = 0;

  // Head 6DoF XYZ (3 floats)
  floats[offset++] = frame.headPosition6DoF[0];
  floats[offset++] = frame.headPosition6DoF[1];
  floats[offset++] = frame.headPosition6DoF[2];

  const writeHand = (hand: SolvedHand) => {
    // Base pose (7 floats)
    floats[offset++] = hand.basePosition[0];
    floats[offset++] = hand.basePosition[1];
    floats[offset++] = hand.basePosition[2];
    floats[offset++] = hand.baseOrientation[0];
    floats[offset++] = hand.baseOrientation[1];
    floats[offset++] = hand.baseOrientation[2];
    floats[offset++] = hand.baseOrientation[3];

    // 31 Parent-Space Bones (31 * 7 = 217 floats)
    for (let b = 0; b < 31; b++) {
      const bone = hand.bones[b];
      floats[offset++] = bone.position[0];
      floats[offset++] = bone.position[1];
      floats[offset++] = bone.position[2];
      floats[offset++] = bone.orientation[0];
      floats[offset++] = bone.orientation[1];
      floats[offset++] = bone.orientation[2];
      floats[offset++] = bone.orientation[3];
    }

    // Legacy Controller Emulation Channels (6 floats: trigger, grip, btnA, btnB, joyX, joyY)
    // Primary click = gated thumb+middle pinch (binary: no analog index-pinch ramp -> no accidental half-presses)
    const triggerVal = hand.pinch.clickPressed ? 1.0 : 0.0;
    const gripAvg = legacy
      ? (hand.pinch.curlValues[2] + hand.pinch.curlValues[3] + hand.pinch.curlValues[4]) / 3
      : 0.0;
    floats[offset++] = triggerVal;
    floats[offset++] = gripAvg;
    floats[offset++] = hand.pinch.buttonA ? 1.0 : 0.0;
    floats[offset++] = hand.pinch.buttonB ? 1.0 : 0.0;
    floats[offset++] = hand.pinch.joystickXY[0];
    floats[offset++] = hand.pinch.joystickXY[1];
  };

  writeHand(frame.leftHand);
  writeHand(frame.rightHand);

  // 7 Virtual Vive Trackers (7 * 8 = 56 floats)
  for (let i = 0; i < 7; i++) {
    const tr = frame.trackers[i];
    floats[offset++] = tr && tr.enabled && tr.tracked ? 1.0 : 0.0;
    floats[offset++] = tr ? tr.position[0] : 0;
    floats[offset++] = tr ? tr.position[1] : 0;
    floats[offset++] = tr ? tr.position[2] : 0;
    floats[offset++] = tr ? tr.orientation[0] : 0;
    floats[offset++] = tr ? tr.orientation[1] : 0;
    floats[offset++] = tr ? tr.orientation[2] : 0;
    floats[offset++] = tr ? tr.orientation[3] : 1;
  }

  return buffer;
}

export class SteamVRLocalBridgeClient {
  private ws: WebSocket | null = null;
  private packetsSent = 0;
  private lastRateTs = performance.now();
  public currentHz = 0;

  connect(url: string, onStatusChange?: () => void): void {
    this.disconnect();
    if (!url) return;
    try {
      const sock = new WebSocket(url);
      sock.binaryType = 'arraybuffer';
      sock.onopen = () => onStatusChange?.();
      sock.onclose = () => onStatusChange?.();
      sock.onerror = () => onStatusChange?.();
      this.ws = sock;
    } catch {
      this.ws = null;
      onStatusChange?.();
    }
  }

  disconnect(): void {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.currentHz = 0;
  }

  get status(): 'connected' | 'connecting' | 'disconnected' {
    if (!this.ws) return 'disconnected';
    if (this.ws.readyState === WebSocket.OPEN) return 'connected';
    if (this.ws.readyState === WebSocket.CONNECTING) return 'connecting';
    return 'disconnected';
  }

  sendFrame(frame: SolvedVRFrame, cfg: StudioTuningConfig): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    // Prevent socket backpressure buffering for ultra-low latency
    if (this.ws.bufferedAmount > PACKET_BYTE_LENGTH * 2) return;

    const packet = serializeVRFrameToBinary(frame, cfg);
    this.ws.send(packet);
    this.packetsSent++;

    const now = performance.now();
    if (now - this.lastRateTs >= 1000) {
      this.currentHz = Math.round((this.packetsSent * 1000) / (now - this.lastRateTs));
      this.packetsSent = 0;
      this.lastRateTs = now;
    }
  }
}
