#include "shared_state.h"
#include <openvr_driver.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace mpvr {

static vr::HmdQuaternion_t ToOpenVRQuat(const float q[4]) {
    // Incoming format is [x, y, z, w]; OpenVR HmdQuaternion_t is {w, x, y, z}
    vr::HmdQuaternion_t out{};
    out.w = static_cast<double>(q[3]);
    out.x = static_cast<double>(q[0]);
    out.y = static_cast<double>(q[1]);
    out.z = static_cast<double>(q[2]);
    return out;
}

static vr::HmdQuaternionf_t ToOpenVRQuatf(const float q[4]) {
    vr::HmdQuaternionf_t out{};
    out.w = q[3];
    out.x = q[0];
    out.y = q[1];
    out.z = q[2];
    return out;
}

static vr::HmdVector4_t ToOpenVRPos4(const float p[3]) {
    vr::HmdVector4_t out{};
    out.v[0] = p[0];
    out.v[1] = p[1];
    out.v[2] = p[2];
    out.v[3] = 1.0f;
    return out;
}

/**
 * Controllerless 31-Bone Skeletal Hand Device (Apple Vision Pro / ALVR style VRSkeletalTracking_Full)
 * with switchable Legacy Controller Emulation channels for non-hand-tracking SteamVR games.
 */
class SkeletalHandDevice final : public vr::ITrackedDeviceServerDriver {
public:
    explicit SkeletalHandDevice(bool isRight)
        : m_isRight(isRight),
          m_serial(isRight ? "MPVR_HAND_RIGHT" : "MPVR_HAND_LEFT") {}

    const std::string& GetSerial() const { return m_serial; }

    vr::EVRInitError Activate(uint32_t unObjectId) override {
        m_objectId = unObjectId;
        vr::PropertyContainerHandle_t props =
            vr::VRProperties()->TrackedDeviceToPropertyContainer(m_objectId);

        vr::VRProperties()->SetStringProperty(props, vr::Prop_ModelNumber_String, "MediaPipe_31Bone_Hand");
        vr::VRProperties()->SetStringProperty(props, vr::Prop_ManufacturerName_String, "MediaPipeVRStudio");
        vr::VRProperties()->SetStringProperty(
            props,
            vr::Prop_RenderModelName_String,
            m_isRight ? "{indexcontroller}valve_controller_knu_1_0_right"
                      : "{indexcontroller}valve_controller_knu_1_0_left"
        );
        vr::VRProperties()->SetInt32Property(
            props,
            vr::Prop_ControllerRoleHint_Int32,
            m_isRight ? vr::TrackedControllerRole_RightHand : vr::TrackedControllerRole_LeftHand
        );
        vr::VRProperties()->SetStringProperty(
            props,
            vr::Prop_InputProfilePath_String,
            "{mediapipe_vr}/input/mediapipe_hand_profile.json"
        );
        vr::VRProperties()->SetStringProperty(
            props,
            vr::Prop_ControllerType_String,
            "mediapipe_hand"
        );

        // Register 31-Bone Full Optical Skeletal Hand Component (VRSkeletalTracking_Full)
        vr::VRDriverInput()->CreateSkeletonComponent(
            props,
            m_isRight ? "/input/skeleton/right" : "/input/skeleton/left",
            m_isRight ? "/skeleton/hand/right" : "/skeleton/hand/left",
            "/pose/raw",
            vr::VRSkeletalTracking_Full,
            nullptr,
            0,
            &m_skeletonHandle
        );

        // Minimal dashboard + optional Legacy Controller Emulation components
        vr::VRDriverInput()->CreateBooleanComponent(props, "/input/system/click", &m_sysClick);
        vr::VRDriverInput()->CreateScalarComponent(
            props, "/input/trigger/value", &m_triggerVal, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedOneSided
        );
        vr::VRDriverInput()->CreateBooleanComponent(props, "/input/trigger/click", &m_triggerClick);
        vr::VRDriverInput()->CreateScalarComponent(
            props, "/input/grip/value", &m_gripVal, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedOneSided
        );
        vr::VRDriverInput()->CreateBooleanComponent(props, "/input/a/click", &m_btnA);
        vr::VRDriverInput()->CreateBooleanComponent(props, "/input/b/click", &m_btnB);
        vr::VRDriverInput()->CreateScalarComponent(
            props, "/input/thumbstick/x", &m_joyX, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedTwoSided
        );
        vr::VRDriverInput()->CreateScalarComponent(
            props, "/input/thumbstick/y", &m_joyY, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedTwoSided
        );

        return vr::VRInitError_None;
    }

    void Deactivate() override { m_objectId = vr::k_unTrackedDeviceIndexInvalid; }
    void EnterStandby() override {}
    void* GetComponent(const char*) override { return nullptr; }
    void DebugRequest(const char*, char* pchResponseBuffer, uint32_t unBufferSize) override {
        if (unBufferSize > 0) pchResponseBuffer[0] = '\0';
    }

    vr::DriverPose_t GetPose() override { return m_lastPose; }

    void UpdateFromShared(const MPVRHandPayload& data, bool isTracked, bool legacyEmulation) {
        if (m_objectId == vr::k_unTrackedDeviceIndexInvalid) return;

        vr::DriverPose_t pose{};
        pose.poseIsValid = isTracked;
        pose.deviceIsConnected = true;
        pose.result = isTracked ? vr::TrackingResult_Running_OK : vr::TrackingResult_Running_OutOfRange;
        pose.qWorldFromDriverRotation = {1.0, 0.0, 0.0, 0.0};
        pose.qDriverFromHeadRotation = {1.0, 0.0, 0.0, 0.0};

        pose.vecPosition[0] = static_cast<double>(data.basePos[0]);
        pose.vecPosition[1] = static_cast<double>(data.basePos[1]);
        pose.vecPosition[2] = static_cast<double>(data.basePos[2]);
        pose.qRotation = ToOpenVRQuat(data.baseQuat);

        m_lastPose = pose;
        vr::VRServerDriverHost()->TrackedDevicePoseUpdated(m_objectId, m_lastPose, sizeof(vr::DriverPose_t));

        if (!isTracked) return;

        vr::VRBoneTransform_t vrBones[31];
        for (int i = 0; i < 31; ++i) {
            vrBones[i].position = ToOpenVRPos4(data.bones[i].pos);
            vrBones[i].orientation = ToOpenVRQuatf(data.bones[i].quat);
        }

        // Update both WithoutController (used by VRChat & OpenXR Hand Tracking) and WithController streams
        vr::VRDriverInput()->UpdateSkeletonComponent(
            m_skeletonHandle, vr::VRSkeletalMotionRange_WithoutController, vrBones, 31
        );
        vr::VRDriverInput()->UpdateSkeletonComponent(
            m_skeletonHandle, vr::VRSkeletalMotionRange_WithController, vrBones, 31
        );

        // Only emit fake button/trigger events when Legacy Controller Emulation is explicitly enabled
        // so we never double-click in native VRSkeletalTracking_Full applications like VRChat!
        if (legacyEmulation) {
            vr::VRDriverInput()->UpdateScalarComponent(m_triggerVal, data.trigger, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_triggerClick, data.trigger > 0.85f, 0.0);
            vr::VRDriverInput()->UpdateScalarComponent(m_gripVal, data.grip, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_btnA, data.buttonA > 0.5f, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_btnB, data.buttonB > 0.5f, 0.0);
            vr::VRDriverInput()->UpdateScalarComponent(m_joyX, data.joystickX, 0.0);
            vr::VRDriverInput()->UpdateScalarComponent(m_joyY, data.joystickY, 0.0);
        } else {
            vr::VRDriverInput()->UpdateScalarComponent(m_triggerVal, 0.0f, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_triggerClick, false, 0.0);
            vr::VRDriverInput()->UpdateScalarComponent(m_gripVal, 0.0f, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_btnA, false, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_btnB, false, 0.0);
            vr::VRDriverInput()->UpdateScalarComponent(m_joyX, 0.0f, 0.0);
            vr::VRDriverInput()->UpdateScalarComponent(m_joyY, 0.0f, 0.0);
        }
    }

private:
    bool m_isRight;
    std::string m_serial;
    uint32_t m_objectId = vr::k_unTrackedDeviceIndexInvalid;
    vr::DriverPose_t m_lastPose{};

    vr::VRInputComponentHandle_t m_skeletonHandle = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_sysClick = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_triggerVal = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_triggerClick = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_gripVal = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_btnA = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_btnB = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_joyX = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_joyY = vr::k_ulInvalidInputComponentHandle;
};

/**
 * Virtual HTC Vive Tracker for Full-Body Tracking (Waist, Left/Right Foot, Elbows, Knees).
 */
class VirtualBodyTracker final : public vr::ITrackedDeviceServerDriver {
public:
    VirtualBodyTracker(std::string serial, std::string roleName)
        : m_serial(std::move(serial)), m_roleName(std::move(roleName)) {}

    const std::string& GetSerial() const { return m_serial; }

    vr::EVRInitError Activate(uint32_t unObjectId) override {
        m_objectId = unObjectId;
        vr::PropertyContainerHandle_t props =
            vr::VRProperties()->TrackedDeviceToPropertyContainer(m_objectId);

        vr::VRProperties()->SetStringProperty(props, vr::Prop_ModelNumber_String, "Vive Tracker Pro MV");
        vr::VRProperties()->SetStringProperty(props, vr::Prop_RenderModelName_String, "{htc}vr_tracker_vive_1_0");
        vr::VRProperties()->SetStringProperty(props, vr::Prop_ManufacturerName_String, "HTC");
        vr::VRProperties()->SetStringProperty(
            props, vr::Prop_InputProfilePath_String, "{htc}/input/vive_tracker_profile.json"
        );
        vr::VRProperties()->SetStringProperty(props, vr::Prop_ControllerType_String, m_roleName.c_str());
        vr::VRProperties()->SetInt32Property(
            props, vr::Prop_ControllerRoleHint_Int32, vr::TrackedControllerRole_OptOut
        );

        return vr::VRInitError_None;
    }

    void Deactivate() override { m_objectId = vr::k_unTrackedDeviceIndexInvalid; }
    void EnterStandby() override {}
    void* GetComponent(const char*) override { return nullptr; }
    void DebugRequest(const char*, char* pchResponseBuffer, uint32_t unBufferSize) override {
        if (unBufferSize > 0) pchResponseBuffer[0] = '\0';
    }

    vr::DriverPose_t GetPose() override { return m_lastPose; }

    void UpdateFromShared(const MPVRTrackerPayload& payload, bool streamActive) {
        if (m_objectId == vr::k_unTrackedDeviceIndexInvalid) return;
        const bool enabled = streamActive && (payload.active > 0.5f);

        vr::DriverPose_t pose{};
        pose.deviceIsConnected = enabled;
        pose.poseIsValid = enabled;
        pose.result = enabled ? vr::TrackingResult_Running_OK : vr::TrackingResult_Uninitialized;
        pose.qWorldFromDriverRotation = {1.0, 0.0, 0.0, 0.0};
        pose.qDriverFromHeadRotation = {1.0, 0.0, 0.0, 0.0};

        pose.vecPosition[0] = static_cast<double>(payload.pos[0]);
        pose.vecPosition[1] = static_cast<double>(payload.pos[1]);
        pose.vecPosition[2] = static_cast<double>(payload.pos[2]);
        pose.qRotation = ToOpenVRQuat(payload.quat);

        m_lastPose = pose;
        vr::VRServerDriverHost()->TrackedDevicePoseUpdated(m_objectId, m_lastPose, sizeof(vr::DriverPose_t));
    }

private:
    std::string m_serial;
    std::string m_roleName;
    uint32_t m_objectId = vr::k_unTrackedDeviceIndexInvalid;
    vr::DriverPose_t m_lastPose{};
};

class MediaPipeVRDriverProvider final : public vr::IServerTrackedDeviceProvider {
public:
    vr::EVRInitError Init(vr::IVRDriverContext* pDriverContext) override {
        VR_INIT_SERVER_DRIVER_CONTEXT(pDriverContext);

        m_leftHand = std::make_unique<SkeletalHandDevice>(false);
        m_rightHand = std::make_unique<SkeletalHandDevice>(true);

        vr::VRServerDriverHost()->TrackedDeviceAdded(
            m_leftHand->GetSerial().c_str(), vr::TrackedDeviceClass_Controller, m_leftHand.get()
        );
        vr::VRServerDriverHost()->TrackedDeviceAdded(
            m_rightHand->GetSerial().c_str(), vr::TrackedDeviceClass_Controller, m_rightHand.get()
        );

        const std::array<std::pair<const char*, const char*>, 7> trackerSpecs = {{
            {"MPVR_FBT_WAIST", "vive_tracker_waist"},
            {"MPVR_FBT_LEFT_FOOT", "vive_tracker_left_foot"},
            {"MPVR_FBT_RIGHT_FOOT", "vive_tracker_right_foot"},
            {"MPVR_FBT_LEFT_ELBOW", "vive_tracker_left_elbow"},
            {"MPVR_FBT_RIGHT_ELBOW", "vive_tracker_right_elbow"},
            {"MPVR_FBT_LEFT_KNEE", "vive_tracker_left_knee"},
            {"MPVR_FBT_RIGHT_KNEE", "vive_tracker_right_knee"},
        }};

        for (size_t i = 0; i < trackerSpecs.size(); ++i) {
            m_trackers[i] = std::make_unique<VirtualBodyTracker>(
                trackerSpecs[i].first, trackerSpecs[i].second
            );
            vr::VRServerDriverHost()->TrackedDeviceAdded(
                m_trackers[i]->GetSerial().c_str(),
                vr::TrackedDeviceClass_GenericTracker,
                m_trackers[i].get()
            );
        }

        OpenSharedMemory();
        m_running = true;
        m_worker = std::thread(&MediaPipeVRDriverProvider::PollSharedMemoryLoop, this);
        return vr::VRInitError_None;
    }

    void Cleanup() override {
        m_running = false;
        if (m_worker.joinable()) m_worker.join();
        CloseSharedMemory();
        VR_CLEANUP_SERVER_DRIVER_CONTEXT();
    }

    const char* const* GetInterfaceVersions() override { return vr::k_InterfaceVersions; }
    void RunFrame() override {}
    bool ShouldBlockStandbyMode() override { return false; }
    void EnterStandby() override {}
    void LeaveStandby() override {}

private:
    void OpenSharedMemory() {
#ifdef _WIN32
        m_hMapFile = CreateFileMappingA(
            INVALID_HANDLE_VALUE,
            nullptr,
            PAGE_READWRITE,
            0,
            sizeof(SharedMemoryBlock),
            "Local\\MediaPipeVRSharedState"
        );
        if (m_hMapFile) {
            m_sharedPtr = static_cast<SharedMemoryBlock*>(
                MapViewOfFile(m_hMapFile, FILE_MAP_READ, 0, 0, sizeof(SharedMemoryBlock))
            );
        }
#endif
    }

    void CloseSharedMemory() {
#ifdef _WIN32
        if (m_sharedPtr) {
            UnmapViewOfFile(m_sharedPtr);
            m_sharedPtr = nullptr;
        }
        if (m_hMapFile) {
            CloseHandle(m_hMapFile);
            m_hMapFile = nullptr;
        }
#endif
    }

    void PollSharedMemoryLoop() {
        SharedVRPacket localCopy{};
        while (m_running) {
            if (!m_sharedPtr) {
                OpenSharedMemory();
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }

            // Lock-free seqlock read at 90Hz
            uint32_t seq1 = m_sharedPtr->writeLockSeq;
            if ((seq1 & 1u) == 0u) {
                std::memcpy(&localCopy, &m_sharedPtr->packet, sizeof(SharedVRPacket));
                uint32_t seq2 = m_sharedPtr->writeLockSeq;
                if (seq1 == seq2 && localCopy.magic == MPVR_PACKET_MAGIC &&
                    localCopy.version == MPVR_PACKET_VERSION) {
                    const bool leftTracked = (localCopy.flags & MPVR_FLAG_LEFT_TRACKED) != 0;
                    const bool rightTracked = (localCopy.flags & MPVR_FLAG_RIGHT_TRACKED) != 0;
                    const bool legacyMode = (localCopy.flags & MPVR_FLAG_LEGACY_EMULATION) != 0;

                    m_leftHand->UpdateFromShared(localCopy.leftHand, leftTracked, legacyMode);
                    m_rightHand->UpdateFromShared(localCopy.rightHand, rightTracked, legacyMode);

                    for (size_t i = 0; i < 7; ++i) {
                        m_trackers[i]->UpdateFromShared(localCopy.trackers[i], true);
                    }
                }
            }

            std::this_thread::sleep_for(std::chrono::milliseconds(11)); // ~90 Hz
        }
    }

    std::unique_ptr<SkeletalHandDevice> m_leftHand;
    std::unique_ptr<SkeletalHandDevice> m_rightHand;
    std::array<std::unique_ptr<VirtualBodyTracker>, 7> m_trackers;

    std::atomic<bool> m_running{false};
    std::thread m_worker;

#ifdef _WIN32
    HANDLE m_hMapFile = nullptr;
#endif
    SharedMemoryBlock* m_sharedPtr = nullptr;
};

static MediaPipeVRDriverProvider g_driverProvider;

} // namespace mpvr

#if defined(_WIN32)
#define HMD_DLL_EXPORT extern "C" __declspec(dllexport)
#else
#define HMD_DLL_EXPORT extern "C" __attribute__((visibility("default")))
#endif

HMD_DLL_EXPORT void* HmdDriverFactory(const char* pInterfaceName, int* pReturnCode) {
    if (0 == std::strcmp(vr::IServerTrackedDeviceProvider_Version, pInterfaceName)) {
        return &mpvr::g_driverProvider;
    }
    if (pReturnCode) {
        *pReturnCode = vr::VRInitError_Init_InterfaceNotFound;
    }
    return nullptr;
}
