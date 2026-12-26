import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Compass, Eye, Hand, Layers, Sparkles } from 'lucide-react';
import { SteamVRLocalBridgeClient } from './bridge/steamvrBridge';
import { CameraFeedsPanel } from './components/CameraFeedsPanel';
import { ChArUcoModal } from './components/ChArUcoModal';
import {
  ThreeSkeletonViewport,
  ViewportPreset,
} from './components/ThreeSkeletonViewport';
import { TuningInspector } from './components/TuningInspector';
import {
  generateSimulated3CamObservations,
  MultiCameraFusionEngine,
} from './fusion/multiViewDLT';
import { FullBodyTrackerSolver } from './kinematics/fbtSolver';
import { SteamVRHand31Solver } from './kinematics/hand31Solver';
import {
  CameraObservation,
  CameraRole,
  SolvedVRFrame,
  StudioTuningConfig,
} from './types/vr';
import { MediaPipeWebVisionEngine } from './vision/mediapipeEngine';

const STORAGE_KEY = 'mediapipe_vr_studio_cfg_v2';

const DEFAULT_CONFIG: StudioTuningConfig = {
  sourceMode: 'simulator',
  selectedWebcamId: '',
  webcamResolution: '1280x720',
  phoneRelayUrl: 'ws://127.0.0.1:8766',

  filterMinCutoff: 1.35,
  filterBeta: 0.045,
  predictionMs: 12,

  phoneMainFocalWeight: 2.2,
  baselineMeters: 0.72,
  cameraDistanceMeters: 1.75,
  playerHeightMeters: 1.72,
  originOffsetY: 0.0,

  metacarpalRatio: 0.25,
  antiTwistStrength: 0.85,
  pinchActivateMm: 24,
  pinchReleaseMm: 34,
  wristPitchOffsetDeg: 0,

  clickPinchFinger: 'middle',
  pinchButtonsInSkeletalMode: true,
  clickExclusiveMarginMm: 8,
  clickHoldMs: 45,

  steamvrWsUrl: 'ws://127.0.0.1:8765',
  handTrackingMode: 'pure_skeletal_full',
  handSource: 'auto',
  fbtTrackerMode: '7_point',
  enableTrinusHead6DoF: true,
};

function loadSavedConfig(): StudioTuningConfig {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_CONFIG;
    return { ...DEFAULT_CONFIG, ...JSON.parse(raw) };
  } catch {
    return DEFAULT_CONFIG;
  }
}

export const App: React.FC = () => {
  const [config, setConfig] = useState<StudioTuningConfig>(loadSavedConfig);
  const configRef = useRef<StudioTuningConfig>(config);
  configRef.current = config;

  const [preset, setPreset] = useState<ViewportPreset>('full_body');
  const [showBoneAxes, setShowBoneAxes] = useState<boolean>(false);
  const [showCameraCones, setShowCameraCones] = useState<boolean>(true);
  const [charucoOpen, setCharucoOpen] = useState<boolean>(false);

  const [videoDevices, setVideoDevices] = useState<MediaDeviceInfo[]>([]);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [mpDelegate, setMpDelegate] = useState<string>('INIT');

  const [bridgeStatus, setBridgeStatus] = useState<
    'connected' | 'connecting' | 'disconnected'
  >('disconnected');
  const [tPoseCountdown, setTPoseCountdown] = useState<number | null>(null);

  // Throttled UI HUD snapshot (15Hz) while 3D viewport & WebSocket bridge run at full 60Hz
  const [hudFrame, setHudFrame] = useState<SolvedVRFrame | null>(null);
  const [pipelineFps, setPipelineFps] = useState<number>(60);
  const [activeCamCount, setActiveCamCount] = useState<number>(3);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const observationsRef = useRef<Map<CameraRole, CameraObservation>>(new Map());
  const solvedFrameRef = useRef<SolvedVRFrame | null>(null);

  const visionEngineRef = useRef<MediaPipeWebVisionEngine>(new MediaPipeWebVisionEngine());
  const fusionEngineRef = useRef<MultiCameraFusionEngine>(new MultiCameraFusionEngine());
  const leftHandSolverRef = useRef<SteamVRHand31Solver>(new SteamVRHand31Solver('left'));
  const rightHandSolverRef = useRef<SteamVRHand31Solver>(new SteamVRHand31Solver('right'));
  const fbtSolverRef = useRef<FullBodyTrackerSolver>(new FullBodyTrackerSolver());
  const bridgeRef = useRef<SteamVRLocalBridgeClient>(new SteamVRLocalBridgeClient());

  const updateConfig = useCallback((patch: Partial<StudioTuningConfig>) => {
    setConfig((prev) => {
      const next = { ...prev, ...patch };
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
      } catch {
        // Ignore storage quota errors in sandboxed iframes
      }
      return next;
    });
  }, []);

  const handleResetDefaults = useCallback(() => {
    localStorage.removeItem(STORAGE_KEY);
    setConfig(DEFAULT_CONFIG);
    fusionEngineRef.current.resetFilters();
    leftHandSolverRef.current.reset();
    rightHandSolverRef.current.reset();
    fbtSolverRef.current.reset();
  }, []);

  const refreshVideoDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      setVideoDevices(list.filter((d) => d.kind === 'videoinput'));
    } catch {
      // Ignore device enumeration errors prior to permission grant
    }
  }, []);

  // Manage Live Camera (Anker C300) + MediaPipe Tasks Vision lifecycle
  useEffect(() => {
    let activeStream: MediaStream | null = null;
    let cancelled = false;

    const setupLiveMode = async () => {
      setCameraError(null);
      if (config.sourceMode !== 'live_camera') {
        visionEngineRef.current.disconnectPhoneDualCamRelay();
        if (videoRef.current) {
          videoRef.current.srcObject = null;
        }
        return;
      }

      try {
        setMpDelegate('載入中...');
        await visionEngineRef.current.initialize();
        if (cancelled) return;
        setMpDelegate(visionEngineRef.current.activeDelegate);

        const [w, h] =
          config.webcamResolution === '1920x1080' ? [1920, 1080] : [1280, 720];

        const constraints: MediaStreamConstraints = {
          audio: false,
          video: {
            ...(config.selectedWebcamId
              ? { deviceId: { exact: config.selectedWebcamId } }
              : {}),
            width: { ideal: w },
            height: { ideal: h },
            frameRate: { ideal: 60 },
          },
        };

        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }

        activeStream = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
        await refreshVideoDevices();
        visionEngineRef.current.connectPhoneDualCamRelay(config.phoneRelayUrl);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        // Still connect phone relay so phone-in-headset hand tracking works even without a PC webcam
        visionEngineRef.current.connectPhoneDualCamRelay(config.phoneRelayUrl);
        setCameraError(`本機攝影機未開啟 (${msg}) — 若手機頭顯 App 已連線仍可單獨接收手部追蹤`);
      }
    };

    setupLiveMode();

    return () => {
      cancelled = true;
      if (activeStream) {
        activeStream.getTracks().forEach((t) => t.stop());
      }
    };
  }, [
    config.sourceMode,
    config.selectedWebcamId,
    config.webcamResolution,
    config.phoneRelayUrl,
    refreshVideoDevices,
  ]);

  // Main 60Hz Motion Capture -> Weighted 3-View DLT -> 31-Bone Hand & 7-Tracker Solver -> WebSocket Bridge loop
  useEffect(() => {
    let animId = 0;
    let seq = 0;
    let lastHudUpdate = 0;
    let frameCounter = 0;
    let fpsTimer = performance.now();

    const loop = () => {
      animId = requestAnimationFrame(loop);
      const now = performance.now();
      const cfg = configRef.current;

      let obsMap: Map<CameraRole, CameraObservation> | null = null;

      if (cfg.sourceMode === 'live_camera') {
        if (videoRef.current && !cameraError) {
          obsMap = visionEngineRef.current.detectLiveFrame(videoRef.current, now);
        }
        if (!obsMap || obsMap.size === 0) {
          const phoneOnly = visionEngineRef.current.getFreshPhoneObservations(now);
          if (phoneOnly.size > 0) {
            obsMap = phoneOnly;
          } else if (cameraError) {
            obsMap = generateSimulated3CamObservations(now, cfg);
          }
        }
      } else {
        obsMap = generateSimulated3CamObservations(now, cfg);
      }

      if (!obsMap || obsMap.size === 0) return;
      observationsRef.current = obsMap;

      const fused = fusionEngineRef.current.fuseFrame(obsMap, cfg, now);
      const leftHand = leftHandSolverRef.current.solve(
        fused.leftHand21,
        fused.leftCamCount,
        cfg,
        now
      );
      const rightHand = rightHandSolverRef.current.solve(
        fused.rightHand21,
        fused.rightCamCount,
        cfg,
        now
      );
      const fbt = fbtSolverRef.current.solve(fused.body33, cfg, now);

      const solved: SolvedVRFrame = {
        sequence: ++seq,
        timestampMs: now,
        bodyJoints33: fused.body33,
        headPosition6DoF: fbt.head6DoF,
        leftHand,
        rightHand,
        trackers: fbt.trackers,
        handsHeadRelative: fused.handsHeadRelative,
      };

      solvedFrameRef.current = solved;
      bridgeRef.current.sendFrame(solved, cfg);

      frameCounter++;
      if (now - fpsTimer >= 1000) {
        setPipelineFps(Math.round((frameCounter * 1000) / (now - fpsTimer)));
        frameCounter = 0;
        fpsTimer = now;
      }

      if (now - lastHudUpdate >= 66) {
        lastHudUpdate = now;
        setHudFrame(solved);
        setActiveCamCount(obsMap.size);
      }
    };

    loop();
    return () => cancelAnimationFrame(animId);
  }, [cameraError]);

  // 3-Second T-Pose Floor Alignment Wizard
  const handleTriggerTPose = useCallback(() => {
    if (tPoseCountdown !== null) return;
    setTPoseCountdown(3);
    let rem = 3;
    const timer = window.setInterval(() => {
      rem -= 1;
      if (rem > 0) {
        setTPoseCountdown(rem);
      } else {
        window.clearInterval(timer);
        setTPoseCountdown(null);
        const cur = solvedFrameRef.current;
        if (cur) {
          const minAnkleY = Math.min(cur.bodyJoints33[27][1], cur.bodyJoints33[28][1]);
          const currentOffset = configRef.current.originOffsetY;
          const rawAnkleY = minAnkleY - currentOffset;
          const targetFloorOffset = Number((0.07 - rawAnkleY).toFixed(2));
          updateConfig({
            originOffsetY: Math.max(-0.35, Math.min(0.35, targetFloorOffset)),
          });
        }
      }
    }, 1000);
  }, [tPoseCountdown, updateConfig]);

  const handleConnectBridge = useCallback(() => {
    setBridgeStatus('connecting');
    bridgeRef.current.connect(config.steamvrWsUrl, () => {
      setBridgeStatus(bridgeRef.current.status);
    });
  }, [config.steamvrWsUrl]);

  const handleDisconnectBridge = useCallback(() => {
    bridgeRef.current.disconnect();
    setBridgeStatus('disconnected');
  }, []);

  const clickKey = config.clickPinchFinger === 'index' ? 'indexMm' : 'middleMm';
  const clickLabel = config.clickPinchFinger === 'index' ? '食指' : '中指';
  const lPinchMm = hudFrame?.leftHand.pinch[clickKey] ?? 50;
  const rPinchMm = hudFrame?.rightHand.pinch[clickKey] ?? 50;
  const lPinched = hudFrame?.leftHand.pinch.clickPressed ?? false;
  const rPinched = hudFrame?.rightHand.pinch.clickPressed ?? false;

  return (
    <div className="studio-shell">
      {/* Top Studio Header */}
      <header className="studio-header">
        <div className="brand-group">
          <div className="brand-mark">
            <Hand size={17} />
          </div>
          <div>
            <h1 className="brand-title">
              MediaPipe VR Studio — 三鏡全身動捕 &amp; 31 指骨直通調試台
            </h1>
            <div className="brand-subtitle">
              Anker C300 (115°) + 手機超廣角 (120°) + 手機主鏡特寫 (78°) ➔ SteamVR{' '}
              VRSkeletalTracking_Full
            </div>
          </div>
        </div>

        <div className="header-controls">
          {cameraError && (
            <div className="telemetry-strip" style={{ color: 'var(--accent-coral)' }}>
              <span>{cameraError}</span>
            </div>
          )}

          <div className="telemetry-strip">
            <span
              className={`status-dot ${
                config.sourceMode === 'live_camera' && !cameraError ? 'online' : 'sim'
              }`}
            />
            <span>
              {config.sourceMode === 'live_camera' && !cameraError
                ? `LIVE (${activeCamCount} 鏡)`
                : '3-CAM SIM'}
            </span>
            <span>|</span>
            <span>{pipelineFps} FPS</span>
          </div>

          <div className="telemetry-strip">
            <span
              className={`status-dot ${
                bridgeStatus === 'connected' ? 'online' : 'warn'
              }`}
            />
            <span>
              SteamVR:{' '}
              {bridgeStatus === 'connected'
                ? `ONLINE (${bridgeRef.current.currentHz}Hz)`
                : 'DISCONNECTED'}
            </span>
          </div>
        </div>
      </header>

      {/* Main Split Studio */}
      <main className="studio-workspace">
        <div className="stage-column">
          <div className="viewport-container">
            <ThreeSkeletonViewport
              frameRef={solvedFrameRef}
              config={config}
              preset={preset}
              showBoneAxes={showBoneAxes}
              showCameraCones={showCameraCones}
            />

            {/* Floating Viewport Controls & AVP Pinch Distance HUD */}
            <div className="viewport-overlay-top">
              <div className="viewport-toolbar" role="toolbar" aria-label="3D 視角切換">
                <button
                  id="preset-full-body"
                  type="button"
                  className={`btn btn-sm btn-ghost ${preset === 'full_body' ? 'active' : ''}`}
                  onClick={() => setPreset('full_body')}
                >
                  <Eye size={13} /> 全身 FBT
                </button>
                <button
                  id="preset-left-hand"
                  type="button"
                  className={`btn btn-sm btn-ghost ${preset === 'left_hand' ? 'active' : ''}`}
                  onClick={() => setPreset('left_hand')}
                >
                  <Hand size={13} /> 左手 31 骨特寫
                </button>
                <button
                  id="preset-right-hand"
                  type="button"
                  className={`btn btn-sm btn-ghost ${preset === 'right_hand' ? 'active' : ''}`}
                  onClick={() => setPreset('right_hand')}
                >
                  <Hand size={13} /> 右手 31 骨特寫
                </button>
                <button
                  id="preset-top-down"
                  type="button"
                  className={`btn btn-sm btn-ghost ${preset === 'top_down' ? 'active' : ''}`}
                  onClick={() => setPreset('top_down')}
                >
                  <Compass size={13} /> 三鏡俯視錐
                </button>
                <button
                  id="toggle-bone-axes"
                  type="button"
                  className={`btn btn-sm btn-ghost ${showBoneAxes ? 'active' : ''}`}
                  onClick={() => setShowBoneAxes((v) => !v)}
                >
                  <Sparkles size={13} /> 指骨座標軸
                </button>
                <button
                  id="toggle-cam-cones"
                  type="button"
                  className={`btn btn-sm btn-ghost ${showCameraCones ? 'active' : ''}`}
                  onClick={() => setShowCameraCones((v) => !v)}
                >
                  <Layers size={13} /> 鏡頭位置
                </button>
              </div>

              {/* Apple Vision Pro Style Pinch Telemetry HUD */}
              <div className="pinch-hud">
                <div className="pinch-hud-row">
                  <span>L {clickLabel}按鍵</span>
                  <div className="pinch-bar-track">
                    <div
                      className={`pinch-bar-fill ${lPinched ? 'triggered' : ''}`}
                      style={{
                        width: `${Math.max(5, Math.min(100, (1 - lPinchMm / 70) * 100))}%`,
                      }}
                    />
                  </div>
                  <span style={{ color: lPinched ? 'var(--accent-amber)' : undefined }}>
                    {lPinchMm.toFixed(0)}mm {lPinched ? '●' : ''}
                  </span>
                </div>

                <div className="pinch-hud-row">
                  <span>R {clickLabel}按鍵</span>
                  <div className="pinch-bar-track">
                    <div
                      className={`pinch-bar-fill ${rPinched ? 'triggered' : ''}`}
                      style={{
                        width: `${Math.max(5, Math.min(100, (1 - rPinchMm / 70) * 100))}%`,
                      }}
                    />
                  </div>
                  <span style={{ color: rPinched ? 'var(--accent-amber)' : undefined }}>
                    {rPinchMm.toFixed(0)}mm {rPinched ? '●' : ''}
                  </span>
                </div>

                <div
                  className="pinch-hud-row"
                  style={{ color: 'var(--text-muted)', fontSize: '10px' }}
                >
                  <span>
                    L:{hudFrame?.leftHand.activeCameras ?? 0}鏡 / R:
                    {hudFrame?.rightHand.activeCameras ?? 0}鏡
                  </span>
                  <span>
                    Head Z:{(hudFrame?.headPosition6DoF[2] ?? 0).toFixed(2)}m
                  </span>
                </div>
              </div>
            </div>
          </div>

          <CameraFeedsPanel
            observationsRef={observationsRef}
            videoRef={videoRef}
            config={config}
          />
        </div>

        <TuningInspector
          config={config}
          onChange={updateConfig}
          onResetDefaults={handleResetDefaults}
          videoDevices={videoDevices}
          onRefreshCameras={refreshVideoDevices}
          onOpenCharuco={() => setCharucoOpen(true)}
          onTriggerTPoseAlign={handleTriggerTPose}
          tPoseCountdown={tPoseCountdown}
          bridgeStatus={bridgeStatus}
          bridgeHz={bridgeRef.current.currentHz}
          onConnectBridge={handleConnectBridge}
          onDisconnectBridge={handleDisconnectBridge}
          latestFrame={hudFrame}
          mpDelegate={mpDelegate}
        />
      </main>

      <ChArUcoModal open={charucoOpen} onClose={() => setCharucoOpen(false)} />
    </div>
  );
};

export default App;
