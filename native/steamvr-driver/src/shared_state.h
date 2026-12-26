#pragma once
#include <cstdint>

#ifdef _MSC_VER
#pragma pack(push, 1)
#define PACKED_ATTR
#else
#define PACKED_ATTR __attribute__((packed))
#endif

static constexpr uint32_t MPVR_PACKET_MAGIC = 0x56524D50u;   // "MPVR"
static constexpr uint32_t MPVR_PACKET_VERSION = 1u;
static constexpr uint32_t MPVR_STATUS_MAGIC = 0x53545256u;   // "VRTS"
static constexpr uint32_t MPVR_DRIVER_VERSION_INT = 10203u;  // v1.2.3

enum MPVRFlags : uint32_t {
    MPVR_FLAG_LEFT_TRACKED          = (1u << 0),
    MPVR_FLAG_RIGHT_TRACKED         = (1u << 1),
    MPVR_FLAG_LEGACY_EMULATION      = (1u << 2),
    MPVR_FLAG_TRINUS_HEAD_6DOF      = (1u << 3),
    // Hand base poses are relative to the HMD (phone-in-headset egocentric camera);
    // the driver composes them with the live SteamVR HMD pose (Trinus IMU rotation).
    MPVR_FLAG_HANDS_HEAD_RELATIVE   = (1u << 4),
    // Pure skeletal mode still emits the gated pinch buttons (thumb+middle click, ring tap A, pinky B, ring-drag stick)
    MPVR_FLAG_PINCH_BUTTONS         = (1u << 5),
    // Default 0 = bare hands only (no controller 3D mesh rendered); set 1 only if user wants controller mesh for debugging
    MPVR_FLAG_SHOW_CONTROLLER_MODEL = (1u << 6),
};

struct PACKED_ATTR MPVRBoneTransform {
    float pos[3];  // Parent-space meters (+X right, +Y up, -Z forward)
    float quat[4]; // Parent-space [x, y, z, w]
};

struct PACKED_ATTR MPVRHandPayload {
    float basePos[3];
    float baseQuat[4];              // [x, y, z, w]
    MPVRBoneTransform bones[31];    // Authoritative Valve 31-bone Hand Skeleton
    float trigger;                  // 0..1
    float grip;                     // 0..1
    float buttonA;                  // 0 or 1
    float buttonB;                  // 0 or 1
    float joystickX;                // -1..1
    float joystickY;                // -1..1
};

struct PACKED_ATTR MPVRTrackerPayload {
    float active;                   // > 0.5f when enabled & tracked
    float pos[3];
    float quat[4];                  // [x, y, z, w]
};

struct PACKED_ATTR SharedVRPacket {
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
static_assert(sizeof(SharedVRPacket) == 2092, "SharedVRPacket must match 2092 bytes");

struct PACKED_ATTR SharedMemoryBlock {
    volatile uint32_t writeLockSeq; // Even = stable, Odd = writer active
    uint32_t reserved;
    double hostTimestampSec;
    SharedVRPacket packet;
};

static_assert(sizeof(SharedMemoryBlock) == 2108, "SharedMemoryBlock must be 2108 bytes");

/**
 * 2-way live status written by driver_mediapipe_vr.dll into `Local\MediaPipeVRDriverStatus`
 * so MediaPipeVRStudio.exe can display real SteamVR connection / heartbeat / HMD status.
 */
struct PACKED_ATTR MPVRDriverStatusBlock {
    uint32_t magic;          // MPVR_STATUS_MAGIC
    uint32_t driverVersion;  // MPVR_DRIVER_VERSION_INT
    uint32_t heartbeat;      // Increments ~90 times/sec while vrserver is running driver
    uint32_t packetsApplied; // Valid SharedVRPacket frames applied to SteamVR
    uint32_t hmdPoseValid;   // 1 if HMD (Trinus/other) pose is currently valid in SteamVR
    uint32_t leftActive;     // 1 if left hand tracked
    uint32_t rightActive;    // 1 if right hand tracked
    uint32_t trackersActive; // Active FBT tracker count (0..7)
    float hmdPos[3];         // SteamVR HMD position
    float hmdQuat[4];        // SteamVR HMD orientation [x, y, z, w]
    uint32_t reserved;
};

static_assert(sizeof(MPVRDriverStatusBlock) == 64, "MPVRDriverStatusBlock must be 64 bytes");

#ifdef _MSC_VER
#pragma pack(pop)
#endif
