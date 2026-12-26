#pragma once
#include <cstdint>

/**
 * Exact binary layout matching src/bridge/steamvrBridge.ts (2092 bytes)
 * and native/pc-local-relay/relay_server.py.
 */
#pragma pack(push, 4)

static constexpr uint32_t MPVR_PACKET_MAGIC = 0x56524D50u; // "MPVR"
static constexpr uint32_t MPVR_PACKET_VERSION = 1u;

enum MPVRFlags : uint32_t {
    MPVR_FLAG_LEFT_TRACKED      = (1u << 0),
    MPVR_FLAG_RIGHT_TRACKED     = (1u << 1),
    MPVR_FLAG_LEGACY_EMULATION  = (1u << 2),
    MPVR_FLAG_TRINUS_HEAD_6DOF  = (1u << 3),
    // Hand base poses are relative to the HMD (phone-in-headset egocentric camera);
    // the driver composes them with the live SteamVR HMD pose (Trinus IMU rotation).
    MPVR_FLAG_HANDS_HEAD_RELATIVE = (1u << 4),
    // Pure skeletal mode still emits the gated pinch buttons (thumb+middle click, ring tap A, pinky B, ring-drag stick)
    MPVR_FLAG_PINCH_BUTTONS     = (1u << 5),
};

struct MPVRBoneTransform {
    float pos[3];  // Parent-space meters (+X right, +Y up, -Z forward)
    float quat[4]; // Parent-space [x, y, z, w]
};

struct MPVRHandPayload {
    float basePos[3];
    float baseQuat[4];              // [x, y, z, w]
    MPVRBoneTransform bones[31];    // OpenVR 31-bone Hand Skeleton
    float trigger;                  // 0..1
    float grip;                     // 0..1
    float buttonA;                  // 0 or 1
    float buttonB;                  // 0 or 1
    float joystickX;                // -1..1
    float joystickY;                // -1..1
};

struct MPVRTrackerPayload {
    float active;                   // > 0.5f when enabled & tracked
    float pos[3];
    float quat[4];                  // [x, y, z, w]
};

struct SharedVRPacket {
    uint32_t magic;
    uint32_t version;
    uint32_t sequence;
    uint32_t flags;
    float head6DoF[3];
    MPVRHandPayload leftHand;
    MPVRHandPayload rightHand;
    MPVRTrackerPayload trackers[7]; // Waist, LFoot, RFoot, LElbow, RElbow, LKnee, RKnee
};

static_assert(sizeof(MPVRBoneTransform) == 28, "MPVRBoneTransform must be 28 bytes");
static_assert(sizeof(MPVRHandPayload) == 920, "MPVRHandPayload must be 920 bytes (230 floats)");
static_assert(sizeof(MPVRTrackerPayload) == 32, "MPVRTrackerPayload must be 32 bytes (8 floats)");
static_assert(sizeof(SharedVRPacket) == 2092, "SharedVRPacket must be exactly 2092 bytes");

struct SharedMemoryBlock {
    volatile uint32_t writeLockSeq; // Even = stable, Odd = writer active
    uint32_t reserved;
    double lastTimestampSec;
    SharedVRPacket packet;
};

static_assert(sizeof(SharedMemoryBlock) == 2108, "SharedMemoryBlock must be 2108 bytes");

#pragma pack(pop)
