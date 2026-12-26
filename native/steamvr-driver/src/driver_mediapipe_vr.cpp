#include "shared_state.h"
#include <openvr_driver.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace mpvr {

static void DriverLog(const char* msg) {
    if (vr::VRDriverLog()) {
        std::string line = std::string("[MediaPipeVR] ") + msg + "\n";
        vr::VRDriverLog()->Log(line.c_str());
    }
#ifdef _WIN32
    char tempDir[MAX_PATH]{};
    if (GetTempPathA(MAX_PATH, tempDir) > 0) {
        std::string path = std::string(tempDir) + "mediapipe_vr_driver.log";
        if (FILE* f = std::fopen(path.c_str(), "a")) {
            std::fprintf(f, "[MediaPipeVR] %s\n", msg);
            std::fclose(f);
        }
    }
#endif
}

static vr::DriverPose_t MakeDefaultPose(bool connected) {
    vr::DriverPose_t pose{};
    pose.poseIsValid = false;
    pose.deviceIsConnected = connected;
    pose.result = connected ? vr::TrackingResult_Running_OutOfRange : vr::TrackingResult_Uninitialized;
    pose.qWorldFromDriverRotation = {1.0, 0.0, 0.0, 0.0};
    pose.qDriverFromHeadRotation = {1.0, 0.0, 0.0, 0.0};
    pose.qRotation = {1.0, 0.0, 0.0, 0.0};
    return pose;
}

static vr::HmdQuaternion_t ToOpenVRQuat(const float q[4]) {
    // Incoming [x, y, z, w] -> OpenVR {w, x, y, z}, normalized for safety
    const double len = std::sqrt(
        static_cast<double>(q[0]) * q[0] +
        static_cast<double>(q[1]) * q[1] +
        static_cast<double>(q[2]) * q[2] +
        static_cast<double>(q[3]) * q[3]
    );
    if (len < 1e-6) return {1.0, 0.0, 0.0, 0.0};
    return {q[3] / len, q[0] / len, q[1] / len, q[2] / len};
}

static vr::HmdQuaternionf_t ToOpenVRQuatf(const float q[4]) {
    const float len = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (len < 1e-6f) return {1.0f, 0.0f, 0.0f, 0.0f};
    return {q[3] / len, q[0] / len, q[1] / len, q[2] / len};
}

static vr::HmdVector4_t ToOpenVRPos4(const float p[3]) {
    vr::HmdVector4_t out{};
    out.v[0] = p[0];
    out.v[1] = p[1];
    out.v[2] = p[2];
    out.v[3] = 1.0f;
    return out;
}

static void MatToQuat(const vr::HmdMatrix34_t& m, float out[4]) {
    const float t = m.m[0][0] + m.m[1][1] + m.m[2][2];
    float x, y, z, w;
    if (t > 0.0f) {
        const float s = std::sqrt(t + 1.0f) * 2.0f;
        w = 0.25f * s;
        x = (m.m[2][1] - m.m[1][2]) / s;
        y = (m.m[0][2] - m.m[2][0]) / s;
        z = (m.m[1][0] - m.m[0][1]) / s;
    } else if (m.m[0][0] > m.m[1][1] && m.m[0][0] > m.m[2][2]) {
        const float s = std::sqrt(1.0f + m.m[0][0] - m.m[1][1] - m.m[2][2]) * 2.0f;
        w = (m.m[2][1] - m.m[1][2]) / s;
        x = 0.25f * s;
        y = (m.m[0][1] + m.m[1][0]) / s;
        z = (m.m[0][2] + m.m[2][0]) / s;
    } else if (m.m[1][1] > m.m[2][2]) {
        const float s = std::sqrt(1.0f + m.m[1][1] - m.m[0][0] - m.m[2][2]) * 2.0f;
        w = (m.m[0][2] - m.m[2][0]) / s;
        x = (m.m[0][1] + m.m[1][0]) / s;
        y = 0.25f * s;
        z = (m.m[1][2] + m.m[2][1]) / s;
    } else {
        const float s = std::sqrt(1.0f + m.m[2][2] - m.m[0][0] - m.m[1][1]) * 2.0f;
        w = (m.m[1][0] - m.m[0][1]) / s;
        x = (m.m[0][2] + m.m[2][0]) / s;
        y = (m.m[1][2] + m.m[2][1]) / s;
        z = 0.25f * s;
    }
    out[0] = x; out[1] = y; out[2] = z; out[3] = w;
}

static void QuatMul(const float a[4], const float b[4], float out[4]) {
    const float x = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
    const float y = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
    const float z = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
    const float w = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
    out[0] = x; out[1] = y; out[2] = z; out[3] = w;
}

static bool ReadLiveHmdPose(vr::HmdMatrix34_t& matOut, float posOut[3], float quatOut[4]) {
    vr::TrackedDevicePose_t hmd{};
    vr::VRServerDriverHost()->GetRawTrackedDevicePoses(0.0f, &hmd, 1);
    if (!hmd.bPoseIsValid) return false;
    matOut = hmd.mDeviceToAbsoluteTracking;
    posOut[0] = matOut.m[0][3];
    posOut[1] = matOut.m[1][3];
    posOut[2] = matOut.m[2][3];
    MatToQuat(matOut, quatOut);
    return true;
}

/**
 * Compose a head-relative hand pose with the live SteamVR HMD pose (e.g. Trinus VR IMU rotation).
 * If HMD pose isn't active yet, falls back to standing head height (0, 1.50, 0) so hands stay visible for testing.
 */
static void ComposeWithHmdOrFallback(
    MPVRHandPayload& hand,
    bool hmdValid,
    const vr::HmdMatrix34_t& hmdMat,
    const float hmdQuat[4]
) {
    if (!hmdValid) {
        hand.basePos[1] += 1.50f;
        return;
    }
    const float p[3] = {hand.basePos[0], hand.basePos[1], hand.basePos[2]};
    for (int r = 0; r < 3; ++r) {
        hand.basePos[r] = hmdMat.m[r][0] * p[0] + hmdMat.m[r][1] * p[1] + hmdMat.m[r][2] * p[2] + hmdMat.m[r][3];
    }
    float q[4];
    QuatMul(hmdQuat, hand.baseQuat, q);
    std::memcpy(hand.baseQuat, q, sizeof(q));
}

/**
 * Valve Index ("knuckles") compatible 31-bone full skeletal hand controller.
 * Using built-in `{indexcontroller}/input/index_controller_profile.json` ensures immediate
 * out-of-the-box compatibility with SteamVR Dashboard clicking, VRChat finger tracking, and all SteamVR games.
 */
class SkeletalHandDevice final : public vr::ITrackedDeviceServerDriver {
public:
    explicit SkeletalHandDevice(bool isRight)
        : m_isRight(isRight),
          m_serial(isRight ? "MPVR_HAND_RIGHT" : "MPVR_HAND_LEFT"),
          m_lastPose(MakeDefaultPose(true)) {}

    const std::string& GetSerial() const { return m_serial; }

    vr::EVRInitError Activate(uint32_t unObjectId) override {
        m_objectId = unObjectId;
        vr::PropertyContainerHandle_t props =
            vr::VRProperties()->TrackedDeviceToPropertyContainer(m_objectId);

        vr::VRProperties()->SetStringProperty(props, vr::Prop_TrackingSystemName_String, "mediapipe_vr");
        vr::VRProperties()->SetStringProperty(props, vr::Prop_SerialNumber_String, m_serial.c_str());
        vr::VRProperties()->SetStringProperty(
            props, vr::Prop_ModelNumber_String, m_isRight ? "Knuckles Right" : "Knuckles Left"
        );
        vr::VRProperties()->SetStringProperty(props, vr::Prop_ManufacturerName_String, "Valve");
        // Bare-hand mode by default: empty render model hides the plastic controller 3D mesh
        // while keeping full 31-bone skeletal hands + Dashboard laser pointer (/pose/tip).
        vr::VRProperties()->SetStringProperty(props, vr::Prop_RenderModelName_String, "");
        m_showingControllerModel = false;
        vr::VRProperties()->SetInt32Property(
            props,
            vr::Prop_ControllerRoleHint_Int32,
            m_isRight ? vr::TrackedControllerRole_RightHand : vr::TrackedControllerRole_LeftHand
        );
        vr::VRProperties()->SetStringProperty(
            props,
            vr::Prop_InputProfilePath_String,
            "{indexcontroller}/input/index_controller_profile.json"
        );
        vr::VRProperties()->SetStringProperty(props, vr::Prop_ControllerType_String, "knuckles");
        vr::VRProperties()->SetInt32Property(props, vr::Prop_DeviceClass_Int32, vr::TrackedDeviceClass_Controller);
        vr::VRProperties()->SetBoolProperty(props, vr::Prop_Identifiable_Bool, false);

        // Valid 31-bone grip-limit reference pose (never pass nullptr/0 to CreateSkeletonComponent!)
        vr::VRBoneTransform_t gripLimit[31]{};
        for (int i = 0; i < 31; ++i) {
            gripLimit[i].position = {0.0f, 0.0f, 0.0f, 1.0f};
            gripLimit[i].orientation = {1.0f, 0.0f, 0.0f, 0.0f};
        }

        const vr::EVRInputError skErr = vr::VRDriverInput()->CreateSkeletonComponent(
            props,
            m_isRight ? "/input/skeleton/right" : "/input/skeleton/left",
            m_isRight ? "/skeleton/hand/right" : "/skeleton/hand/left",
            "/pose/raw",
            vr::VRSkeletalTracking_Full,
            gripLimit,
            31,
            &m_skeletonHandle
        );
        if (skErr != vr::VRInputError_None) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "CreateSkeletonComponent (%s) error=%d", m_serial.c_str(), (int)skErr);
            DriverLog(buf);
        }

        // Standard Valve Index input channels
        vr::VRDriverInput()->CreateBooleanComponent(props, "/input/system/click", &m_sysClick);
        vr::VRDriverInput()->CreateBooleanComponent(props, "/input/system/touch", &m_sysTouch);

        vr::VRDriverInput()->CreateScalarComponent(
            props, "/input/trigger/value", &m_triggerVal, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedOneSided
        );
        vr::VRDriverInput()->CreateBooleanComponent(props, "/input/trigger/click", &m_triggerClick);
        vr::VRDriverInput()->CreateBooleanComponent(props, "/input/trigger/touch", &m_triggerTouch);

        vr::VRDriverInput()->CreateScalarComponent(
            props, "/input/grip/value", &m_gripVal, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedOneSided
        );
        vr::VRDriverInput()->CreateScalarComponent(
            props, "/input/grip/force", &m_gripForce, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedOneSided
        );
        vr::VRDriverInput()->CreateBooleanComponent(props, "/input/grip/touch", &m_gripTouch);

        vr::VRDriverInput()->CreateBooleanComponent(props, "/input/a/click", &m_btnA);
        vr::VRDriverInput()->CreateBooleanComponent(props, "/input/a/touch", &m_btnATouch);
        vr::VRDriverInput()->CreateBooleanComponent(props, "/input/b/click", &m_btnB);
        vr::VRDriverInput()->CreateBooleanComponent(props, "/input/b/touch", &m_btnBTouch);

        vr::VRDriverInput()->CreateScalarComponent(
            props, "/input/thumbstick/x", &m_joyX, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedTwoSided
        );
        vr::VRDriverInput()->CreateScalarComponent(
            props, "/input/thumbstick/y", &m_joyY, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedTwoSided
        );
        vr::VRDriverInput()->CreateBooleanComponent(props, "/input/thumbstick/click", &m_joyClick);
        vr::VRDriverInput()->CreateBooleanComponent(props, "/input/thumbstick/touch", &m_joyTouch);

        vr::VRDriverInput()->CreateScalarComponent(
            props, "/input/trackpad/x", &m_padX, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedTwoSided
        );
        vr::VRDriverInput()->CreateScalarComponent(
            props, "/input/trackpad/y", &m_padY, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedTwoSided
        );
        vr::VRDriverInput()->CreateScalarComponent(
            props, "/input/trackpad/force", &m_padForce, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedOneSided
        );
        vr::VRDriverInput()->CreateBooleanComponent(props, "/input/trackpad/touch", &m_padTouch);

        vr::VRDriverInput()->CreateScalarComponent(
            props, "/input/finger/index", &m_fingerIndex, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedOneSided
        );
        vr::VRDriverInput()->CreateScalarComponent(
            props, "/input/finger/middle", &m_fingerMiddle, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedOneSided
        );
        vr::VRDriverInput()->CreateScalarComponent(
            props, "/input/finger/ring", &m_fingerRing, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedOneSided
        );
        vr::VRDriverInput()->CreateScalarComponent(
            props, "/input/finger/pinky", &m_fingerPinky, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedOneSided
        );

        vr::VRServerDriverHost()->TrackedDevicePoseUpdated(m_objectId, m_lastPose, sizeof(vr::DriverPose_t));
        DriverLog((std::string("Activated hand controller: ") + m_serial).c_str());
        return vr::VRInitError_None;
    }

    void Deactivate() override { m_objectId = vr::k_unTrackedDeviceIndexInvalid; }
    void EnterStandby() override {}
    void* GetComponent(const char*) override { return nullptr; }
    void DebugRequest(const char*, char* pchResponseBuffer, uint32_t unBufferSize) override {
        if (unBufferSize > 0) pchResponseBuffer[0] = '\0';
    }

    vr::DriverPose_t GetPose() override { return m_lastPose; }

    void UpdateFromShared(
        const MPVRHandPayload& data, bool isTracked, bool legacyEmulation, bool pinchButtons, bool showControllerModel
    ) {
        if (m_objectId == vr::k_unTrackedDeviceIndexInvalid) return;

        if (showControllerModel != m_showingControllerModel) {
            m_showingControllerModel = showControllerModel;
            vr::PropertyContainerHandle_t props =
                vr::VRProperties()->TrackedDeviceToPropertyContainer(m_objectId);
            const char* model = showControllerModel
                ? (m_isRight ? "{indexcontroller}valve_controller_knu_1_0_right"
                             : "{indexcontroller}valve_controller_knu_1_0_left")
                : "";
            vr::VRProperties()->SetStringProperty(props, vr::Prop_RenderModelName_String, model);
        }

        vr::DriverPose_t pose = MakeDefaultPose(true);
        pose.poseIsValid = isTracked;
        pose.result = isTracked ? vr::TrackingResult_Running_OK : vr::TrackingResult_Running_OutOfRange;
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

        vr::VRDriverInput()->UpdateSkeletonComponent(
            m_skeletonHandle, vr::VRSkeletalMotionRange_WithoutController, vrBones, 31
        );
        vr::VRDriverInput()->UpdateSkeletonComponent(
            m_skeletonHandle, vr::VRSkeletalMotionRange_WithController, vrBones, 31
        );

        const bool emitBtns = legacyEmulation || pinchButtons;
        if (emitBtns) {
            const bool trigClick = data.trigger > 0.85f;
            const bool trigTouch = data.trigger > 0.05f;
            const bool gripTouch = data.grip > 0.1f;
            const bool btnA = data.buttonA > 0.5f;
            const bool btnB = data.buttonB > 0.5f;
            const bool joyTouch = (std::fabs(data.joystickX) + std::fabs(data.joystickY)) > 0.05f;

            vr::VRDriverInput()->UpdateScalarComponent(m_triggerVal, data.trigger, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_triggerClick, trigClick, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_triggerTouch, trigTouch, 0.0);

            vr::VRDriverInput()->UpdateScalarComponent(m_gripVal, data.grip, 0.0);
            vr::VRDriverInput()->UpdateScalarComponent(m_gripForce, data.grip > 0.85f ? data.grip : 0.0f, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_gripTouch, gripTouch, 0.0);

            vr::VRDriverInput()->UpdateBooleanComponent(m_btnA, btnA, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_btnATouch, btnA, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_btnB, btnB, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_btnBTouch, btnB, 0.0);

            vr::VRDriverInput()->UpdateScalarComponent(m_joyX, data.joystickX, 0.0);
            vr::VRDriverInput()->UpdateScalarComponent(m_joyY, data.joystickY, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_joyTouch, joyTouch, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_joyClick, false, 0.0);
        } else {
            vr::VRDriverInput()->UpdateScalarComponent(m_triggerVal, 0.0f, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_triggerClick, false, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_triggerTouch, false, 0.0);
            vr::VRDriverInput()->UpdateScalarComponent(m_gripVal, 0.0f, 0.0);
            vr::VRDriverInput()->UpdateScalarComponent(m_gripForce, 0.0f, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_gripTouch, false, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_btnA, false, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_btnATouch, false, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_btnB, false, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_btnBTouch, false, 0.0);
            vr::VRDriverInput()->UpdateScalarComponent(m_joyX, 0.0f, 0.0);
            vr::VRDriverInput()->UpdateScalarComponent(m_joyY, 0.0f, 0.0);
            vr::VRDriverInput()->UpdateBooleanComponent(m_joyTouch, false, 0.0);
        }
    }

private:
    bool m_isRight;
    bool m_showingControllerModel = false;
    std::string m_serial;
    uint32_t m_objectId = vr::k_unTrackedDeviceIndexInvalid;
    vr::DriverPose_t m_lastPose{};

    vr::VRInputComponentHandle_t m_skeletonHandle = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_sysClick = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_sysTouch = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_triggerVal = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_triggerClick = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_triggerTouch = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_gripVal = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_gripForce = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_gripTouch = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_btnA = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_btnATouch = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_btnB = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_btnBTouch = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_joyX = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_joyY = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_joyClick = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_joyTouch = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_padX = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_padY = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_padForce = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_padTouch = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_fingerIndex = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_fingerMiddle = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_fingerRing = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_fingerPinky = vr::k_ulInvalidInputComponentHandle;
};

/**
 * Virtual HTC Vive Tracker for Full-Body Tracking (Waist, Left/Right Foot, Elbows, Knees).
 */
class VirtualBodyTracker final : public vr::ITrackedDeviceServerDriver {
public:
    VirtualBodyTracker(std::string serial, std::string roleName)
        : m_serial(std::move(serial)),
          m_roleName(std::move(roleName)),
          m_lastPose(MakeDefaultPose(false)) {}

    const std::string& GetSerial() const { return m_serial; }

    vr::EVRInitError Activate(uint32_t unObjectId) override {
        m_objectId = unObjectId;
        vr::PropertyContainerHandle_t props =
            vr::VRProperties()->TrackedDeviceToPropertyContainer(m_objectId);

        vr::VRProperties()->SetStringProperty(props, vr::Prop_TrackingSystemName_String, "mediapipe_vr");
        vr::VRProperties()->SetStringProperty(props, vr::Prop_SerialNumber_String, m_serial.c_str());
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
        vr::VRProperties()->SetInt32Property(props, vr::Prop_DeviceClass_Int32, vr::TrackedDeviceClass_GenericTracker);

        vr::VRServerDriverHost()->TrackedDevicePoseUpdated(m_objectId, m_lastPose, sizeof(vr::DriverPose_t));
        return vr::VRInitError_None;
    }

    void Deactivate() override { m_objectId = vr::k_unTrackedDeviceIndexInvalid; }
    void EnterStandby() override {}
    void* GetComponent(const char*) override { return nullptr; }
    void DebugRequest(const char*, char* pchResponseBuffer, uint32_t unBufferSize) override {
        if (unBufferSize > 0) pchResponseBuffer[0] = '\0';
    }

    vr::DriverPose_t GetPose() override { return m_lastPose; }

    bool UpdateFromShared(const MPVRTrackerPayload& payload, bool streamActive) {
        if (m_objectId == vr::k_unTrackedDeviceIndexInvalid) return false;
        const bool enabled = streamActive && (payload.active > 0.5f);

        vr::DriverPose_t pose = MakeDefaultPose(enabled);
        pose.poseIsValid = enabled;
        pose.result = enabled ? vr::TrackingResult_Running_OK : vr::TrackingResult_Uninitialized;
        pose.vecPosition[0] = static_cast<double>(payload.pos[0]);
        pose.vecPosition[1] = static_cast<double>(payload.pos[1]);
        pose.vecPosition[2] = static_cast<double>(payload.pos[2]);
        pose.qRotation = ToOpenVRQuat(payload.quat);

        m_lastPose = pose;
        vr::VRServerDriverHost()->TrackedDevicePoseUpdated(m_objectId, m_lastPose, sizeof(vr::DriverPose_t));
        return enabled;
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
        DriverLog("Initializing MediaPipeVR SteamVR Driver v2.0.0 (Bare-Hand 31-bone + 7 FBT Multi-Node)");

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
        DriverLog("Driver worker thread started (90Hz IPC + status heartbeat)");
        return vr::VRInitError_None;
    }

    void Cleanup() override {
        DriverLog("Cleaning up MediaPipeVR driver");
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
        SECURITY_DESCRIPTOR sd{};
        SECURITY_ATTRIBUTES sa{};
        SECURITY_ATTRIBUTES* saPtr = nullptr;
        if (InitializeSecurityDescriptor(&sd, SECURITY_DESCRIPTOR_REVISION) &&
            SetSecurityDescriptorDacl(&sd, TRUE, nullptr, FALSE)) {
            sa.nLength = sizeof(SECURITY_ATTRIBUTES);
            sa.lpSecurityDescriptor = &sd;
            sa.bInheritHandle = FALSE;
            saPtr = &sa;
        }

        if (!m_hMapFile) {
            m_hMapFile = CreateFileMappingA(
                INVALID_HANDLE_VALUE, saPtr, PAGE_READWRITE, 0,
                sizeof(SharedMemoryBlock), "Local\\MediaPipeVRSharedState"
            );
            if (m_hMapFile) {
                m_sharedPtr = static_cast<SharedMemoryBlock*>(
                    MapViewOfFile(m_hMapFile, FILE_MAP_READ, 0, 0, sizeof(SharedMemoryBlock))
                );
            }
        }

        if (!m_hStatusFile) {
            m_hStatusFile = CreateFileMappingA(
                INVALID_HANDLE_VALUE, saPtr, PAGE_READWRITE, 0,
                sizeof(MPVRDriverStatusBlock), "Local\\MediaPipeVRDriverStatus"
            );
            if (m_hStatusFile) {
                m_statusPtr = static_cast<MPVRDriverStatusBlock*>(
                    MapViewOfFile(m_hStatusFile, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(MPVRDriverStatusBlock))
                );
                if (m_statusPtr) {
                    std::memset(m_statusPtr, 0, sizeof(MPVRDriverStatusBlock));
                    m_statusPtr->magic = MPVR_STATUS_MAGIC;
                    m_statusPtr->driverVersion = MPVR_DRIVER_VERSION_INT;
                }
            }
        }
#endif
    }

    void CloseSharedMemory() {
#ifdef _WIN32
        if (m_statusPtr) {
            m_statusPtr->heartbeat = 0;
            UnmapViewOfFile(m_statusPtr);
            m_statusPtr = nullptr;
        }
        if (m_hStatusFile) {
            CloseHandle(m_hStatusFile);
            m_hStatusFile = nullptr;
        }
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
        uint32_t heartbeat = 0;
        uint32_t packetsApplied = 0;
        uint32_t lastSeqSeen = 0;

        while (m_running) {
            if (!m_sharedPtr || !m_statusPtr) {
                OpenSharedMemory();
            }

            vr::HmdMatrix34_t hmdMat{};
            float hmdPos[3] = {0.0f, 1.50f, 0.0f};
            float hmdQuat[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            const bool hmdValid = ReadLiveHmdPose(hmdMat, hmdPos, hmdQuat);

            bool leftActive = false;
            bool rightActive = false;
            uint32_t activeTrackerCount = 0;

            if (m_sharedPtr) {
                uint32_t seq1 = m_sharedPtr->writeLockSeq;
                if ((seq1 & 1u) == 0u) {
                    std::memcpy(&localCopy, &m_sharedPtr->packet, sizeof(SharedVRPacket));
                    uint32_t seq2 = m_sharedPtr->writeLockSeq;
                    if (seq1 == seq2 && localCopy.magic == MPVR_PACKET_MAGIC &&
                        localCopy.version == MPVR_PACKET_VERSION) {
                        const bool leftTracked = (localCopy.flags & MPVR_FLAG_LEFT_TRACKED) != 0;
                        const bool rightTracked = (localCopy.flags & MPVR_FLAG_RIGHT_TRACKED) != 0;
                        const bool legacyMode = (localCopy.flags & MPVR_FLAG_LEGACY_EMULATION) != 0;
                        const bool headRelative = (localCopy.flags & MPVR_FLAG_HANDS_HEAD_RELATIVE) != 0;
                        const bool pinchButtons = (localCopy.flags & MPVR_FLAG_PINCH_BUTTONS) != 0;
                        const bool showCtrlModel = (localCopy.flags & MPVR_FLAG_SHOW_CONTROLLER_MODEL) != 0;

                        if (headRelative) {
                            if (leftTracked) ComposeWithHmdOrFallback(localCopy.leftHand, hmdValid, hmdMat, hmdQuat);
                            if (rightTracked) ComposeWithHmdOrFallback(localCopy.rightHand, hmdValid, hmdMat, hmdQuat);
                        }

                        m_leftHand->UpdateFromShared(localCopy.leftHand, leftTracked, legacyMode, pinchButtons, showCtrlModel);
                        m_rightHand->UpdateFromShared(localCopy.rightHand, rightTracked, legacyMode, pinchButtons, showCtrlModel);
                        leftActive = leftTracked;
                        rightActive = rightTracked;

                        for (size_t i = 0; i < 7; ++i) {
                            if (m_trackers[i]->UpdateFromShared(localCopy.trackers[i], true)) {
                                activeTrackerCount++;
                            }
                        }

                        if (localCopy.sequence != lastSeqSeen) {
                            lastSeqSeen = localCopy.sequence;
                            packetsApplied++;
                        }
                    }
                }
            }

            if (m_statusPtr) {
                m_statusPtr->magic = MPVR_STATUS_MAGIC;
                m_statusPtr->driverVersion = MPVR_DRIVER_VERSION_INT;
                m_statusPtr->heartbeat = ++heartbeat;
                m_statusPtr->packetsApplied = packetsApplied;
                m_statusPtr->hmdPoseValid = hmdValid ? 1u : 0u;
                m_statusPtr->leftActive = leftActive ? 1u : 0u;
                m_statusPtr->rightActive = rightActive ? 1u : 0u;
                m_statusPtr->trackersActive = activeTrackerCount;
                std::memcpy(m_statusPtr->hmdPos, hmdPos, sizeof(hmdPos));
                std::memcpy(m_statusPtr->hmdQuat, hmdQuat, sizeof(hmdQuat));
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
    HANDLE m_hStatusFile = nullptr;
#endif
    SharedMemoryBlock* m_sharedPtr = nullptr;
    MPVRDriverStatusBlock* m_statusPtr = nullptr;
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
