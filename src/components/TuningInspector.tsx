import React, { useState } from 'react';
import {
  Activity,
  BookOpen,
  Camera,
  CheckCircle2,
  Crosshair,
  Download,
  Hand,
  Radio,
  RotateCcw,
  Sliders,
} from 'lucide-react';
import {
  HandSkeletonBone,
  SolvedVRFrame,
  STEAMVR_BONE_NAMES,
  StudioTuningConfig,
} from '../types/vr';

interface Props {
  config: StudioTuningConfig;
  onChange: (patch: Partial<StudioTuningConfig>) => void;
  onResetDefaults: () => void;
  videoDevices: MediaDeviceInfo[];
  onRefreshCameras: () => void;
  onOpenCharuco: () => void;
  onTriggerTPoseAlign: () => void;
  tPoseCountdown: number | null;
  bridgeStatus: 'connected' | 'connecting' | 'disconnected';
  bridgeHz: number;
  onConnectBridge: () => void;
  onDisconnectBridge: () => void;
  latestFrame: SolvedVRFrame | null;
  mpDelegate: string;
}

type InspectorTab = 'cameras' | 'kinematics' | 'output' | 'guide';

const INSPECTED_BONES: HandSkeletonBone[] = [
  HandSkeletonBone.eBone_Wrist,
  HandSkeletonBone.eBone_Thumb1,
  HandSkeletonBone.eBone_Thumb2,
  HandSkeletonBone.eBone_IndexFinger0,
  HandSkeletonBone.eBone_IndexFinger1,
  HandSkeletonBone.eBone_IndexFinger2,
  HandSkeletonBone.eBone_IndexFinger3,
  HandSkeletonBone.eBone_Aux_IndexFinger,
];

export const TuningInspector: React.FC<Props> = ({
  config,
  onChange,
  onResetDefaults,
  videoDevices,
  onRefreshCameras,
  onOpenCharuco,
  onTriggerTPoseAlign,
  tPoseCountdown,
  bridgeStatus,
  bridgeHz,
  onConnectBridge,
  onDisconnectBridge,
  latestFrame,
  mpDelegate,
}) => {
  const [tab, setTab] = useState<InspectorTab>('kinematics');

  const handleExportConfig = () => {
    const blob = new Blob([JSON.stringify(config, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'mediapipe-vr-tuning-profile.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const Switch = ({
    id,
    checked,
    onToggle,
  }: {
    id: string;
    checked: boolean;
    onToggle: () => void;
  }) => (
    <button
      id={id}
      type="button"
      role="switch"
      aria-checked={checked}
      className={`switch-btn ${checked ? 'on' : ''}`}
      onClick={onToggle}
    >
      <span className="switch-knob" />
    </button>
  );

  return (
    <aside className="inspector-column" aria-label="即時調參控制面板">
      <nav className="tab-nav">
        <button
          id="tab-btn-cameras"
          type="button"
          className={`tab-btn ${tab === 'cameras' ? 'active' : ''}`}
          onClick={() => setTab('cameras')}
        >
          <Camera size={15} />
          <span>三鏡與校正</span>
        </button>
        <button
          id="tab-btn-kinematics"
          type="button"
          className={`tab-btn ${tab === 'kinematics' ? 'active' : ''}`}
          onClick={() => setTab('kinematics')}
        >
          <Hand size={15} />
          <span>31指骨調參</span>
        </button>
        <button
          id="tab-btn-output"
          type="button"
          className={`tab-btn ${tab === 'output' ? 'active' : ''}`}
          onClick={() => setTab('output')}
        >
          <Radio size={15} />
          <span>SteamVR橋接</span>
        </button>
        <button
          id="tab-btn-guide"
          type="button"
          className={`tab-btn ${tab === 'guide' ? 'active' : ''}`}
          onClick={() => setTab('guide')}
        >
          <BookOpen size={15} />
          <span>連線指南</span>
        </button>
      </nav>

      <div className="inspector-scroll">
        {tab === 'cameras' && (
          <>
            <div className="section-block">
              <div className="section-header">
                <span className="section-title">
                  <Activity size={14} /> 訊號輸入模式
                </span>
                <span className="cam-tag primary">
                  {config.sourceMode === 'live_camera'
                    ? `MediaPipe ${mpDelegate}`
                    : '3-Cam 模擬器'}
                </span>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                <button
                  id="btn-mode-sim"
                  type="button"
                  className={`btn ${config.sourceMode === 'simulator' ? 'btn-primary' : ''}`}
                  onClick={() => onChange({ sourceMode: 'simulator' })}
                >
                  模擬三鏡動捕源
                </button>
                <button
                  id="btn-mode-live"
                  type="button"
                  className={`btn ${config.sourceMode === 'live_camera' ? 'btn-primary' : ''}`}
                  onClick={() => onChange({ sourceMode: 'live_camera' })}
                >
                  實機 Anker C300
                </button>
              </div>

              {config.sourceMode === 'live_camera' && (
                <>
                  <div className="slider-field">
                    <div className="slider-label-row">
                      <span>電腦廣角鏡頭 (Anker PowerConf C300)</span>
                      <button
                        id="btn-refresh-uvc"
                        type="button"
                        className="btn btn-sm"
                        onClick={onRefreshCameras}
                      >
                        重新掃描
                      </button>
                    </div>
                    <select
                      id="select-webcam-device"
                      value={config.selectedWebcamId}
                      onChange={(e) => onChange({ selectedWebcamId: e.target.value })}
                    >
                      <option value="">預設 UVC 攝影機 (自動選擇)</option>
                      {videoDevices.map((d, i) => (
                        <option key={d.deviceId || i} value={d.deviceId}>
                          {d.label || `USB Camera #${i + 1}`}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="slider-field">
                    <div className="slider-label-row">
                      <span>擷取解析度與幀率</span>
                      <span className="slider-val">60 FPS</span>
                    </div>
                    <select
                      id="select-webcam-res"
                      value={config.webcamResolution}
                      onChange={(e) =>
                        onChange({
                          webcamResolution: e.target.value as '1280x720' | '1920x1080',
                        })
                      }
                    >
                      <option value="1280x720">1280×720 @ 60fps (低延遲推薦)</option>
                      <option value="1920x1080">1920×1080 @ 60fps (遠距高解析)</option>
                    </select>
                  </div>
                </>
              )}

              <div className="hint-box warn">
                <strong>Anker C300 必關檢查：</strong>請先在 AnkerWork 關閉{' '}
                <code>AI Auto-Frame</code> 並鎖定 <code>Fixed Angle 115°</code>，避免自動縮放破壞外參矩陣。
              </div>
            </div>

            <div className="section-block">
              <div className="section-header">
                <span className="section-title">
                  <Crosshair size={14} /> 異質三鏡空間幾何設定
                </span>
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>C300 與手機雙鏡水平基線距離 (B)</span>
                  <span className="slider-val">{config.baselineMeters.toFixed(2)} m</span>
                </div>
                <input
                  id="slider-baseline"
                  type="range"
                  min={0.35}
                  max={1.4}
                  step={0.01}
                  value={config.baselineMeters}
                  onChange={(e) => onChange({ baselineMeters: Number(e.target.value) })}
                />
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>玩家與桌面鏡頭站立距離</span>
                  <span className="slider-val">{config.cameraDistanceMeters.toFixed(2)} m</span>
                </div>
                <input
                  id="slider-cam-dist"
                  type="range"
                  min={1.1}
                  max={2.8}
                  step={0.05}
                  value={config.cameraDistanceMeters}
                  onChange={(e) => onChange({ cameraDistanceMeters: Number(e.target.value) })}
                />
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>玩家真實身高 (自動骨骼比例尺)</span>
                  <span className="slider-val">{config.playerHeightMeters.toFixed(2)} m</span>
                </div>
                <input
                  id="slider-player-height"
                  type="range"
                  min={1.45}
                  max={2.0}
                  step={0.01}
                  value={config.playerHeightMeters}
                  onChange={(e) => onChange({ playerHeightMeters: Number(e.target.value) })}
                />
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>地面高度微調 (Y Offset)</span>
                  <span className="slider-val">{config.originOffsetY.toFixed(2)} m</span>
                </div>
                <input
                  id="slider-origin-y"
                  type="range"
                  min={-0.35}
                  max={0.35}
                  step={0.01}
                  value={config.originOffsetY}
                  onChange={(e) => onChange({ originOffsetY: Number(e.target.value) })}
                />
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>手機雙鏡接收端 (Camera2 Relay)</span>
                </div>
                <input
                  id="input-phone-relay"
                  type="text"
                  value={config.phoneRelayUrl}
                  onChange={(e) => onChange({ phoneRelayUrl: e.target.value })}
                />
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>手部追蹤來源（手機戴在頭顯內 vs 放桌上）</span>
                </div>
                <select
                  id="select-hand-source"
                  value={config.handSource}
                  onChange={(e) =>
                    onChange({ handSource: e.target.value as StudioTuningConfig['handSource'] })
                  }
                >
                  <option value="auto">自動（手機頭顯模式優先，C300 負責全身 FBT）</option>
                  <option value="hmd_phone">強制手機頭顯第一人稱手追（跟隨 Trinus 轉頭）</option>
                  <option value="external_cameras">強制桌面三鏡頭外部 DLT（手機放桌上）</option>
                </select>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                <button
                  id="btn-open-charuco"
                  type="button"
                  className="btn"
                  onClick={onOpenCharuco}
                >
                  ChArUco 校正板
                </button>
                <button
                  id="btn-tpose-align"
                  type="button"
                  className="btn btn-amber"
                  onClick={onTriggerTPoseAlign}
                >
                  {tPoseCountdown !== null
                    ? `請站直平舉 (${tPoseCountdown}s)`
                    : '3秒 T-Pose 對齊'}
                </button>
              </div>
            </div>
          </>
        )}

        {tab === 'kinematics' && (
          <>
            <div className="section-block">
              <div className="section-header">
                <span className="section-title">
                  <Sliders size={14} /> 1€ Filter 防抖與低延遲預測
                </span>
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>靜止穩定度 (Min Cutoff Hz — 越低越穩)</span>
                  <span className="slider-val">{config.filterMinCutoff.toFixed(2)} Hz</span>
                </div>
                <input
                  id="slider-min-cutoff"
                  type="range"
                  min={0.3}
                  max={4.0}
                  step={0.05}
                  value={config.filterMinCutoff}
                  onChange={(e) => onChange({ filterMinCutoff: Number(e.target.value) })}
                />
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>快速跟手靈敏度 (Beta — 越高越零拖影)</span>
                  <span className="slider-val">{config.filterBeta.toFixed(3)}</span>
                </div>
                <input
                  id="slider-beta"
                  type="range"
                  min={0.005}
                  max={0.25}
                  step={0.005}
                  value={config.filterBeta}
                  onChange={(e) => onChange({ filterBeta: Number(e.target.value) })}
                />
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>速度前瞻預測 (Latency Compensation)</span>
                  <span className="slider-val">{config.predictionMs} ms</span>
                </div>
                <input
                  id="slider-prediction"
                  type="range"
                  min={0}
                  max={25}
                  step={1}
                  value={config.predictionMs}
                  onChange={(e) => onChange({ predictionMs: Number(e.target.value) })}
                />
              </div>
            </div>

            <div className="section-block">
              <div className="section-header">
                <span className="section-title">
                  <Hand size={14} /> SteamVR 31 指骨解剖學微調
                </span>
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>手機主鏡頭特寫權重倍率 (Foveated Weight)</span>
                  <span className="slider-val">{config.phoneMainFocalWeight.toFixed(1)}x</span>
                </div>
                <input
                  id="slider-focal-weight"
                  type="range"
                  min={1.0}
                  max={4.0}
                  step={0.1}
                  value={config.phoneMainFocalWeight}
                  onChange={(e) => onChange({ phoneMainFocalWeight: Number(e.target.value) })}
                />
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>掌骨合成起點比例 (Metacarpal Finger0)</span>
                  <span className="slider-val">{(config.metacarpalRatio * 100).toFixed(0)}%</span>
                </div>
                <input
                  id="slider-metacarpal"
                  type="range"
                  min={0.1}
                  max={0.45}
                  step={0.01}
                  value={config.metacarpalRatio}
                  onChange={(e) => onChange({ metacarpalRatio: Number(e.target.value) })}
                />
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>手掌平面防麻花指鎖定 (Anti-Twist Lock)</span>
                  <span className="slider-val">{(config.antiTwistStrength * 100).toFixed(0)}%</span>
                </div>
                <input
                  id="slider-antitwist"
                  type="range"
                  min={0.0}
                  max={1.0}
                  step={0.05}
                  value={config.antiTwistStrength}
                  onChange={(e) => onChange({ antiTwistStrength: Number(e.target.value) })}
                />
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>主按鍵捏合手指（預設中指＋拇指，避免食指誤觸）</span>
                </div>
                <div style={{ display: 'flex', gap: 6 }}>
                  <button
                    id="btn-click-middle"
                    type="button"
                    className={`btn btn-sm ${config.clickPinchFinger !== 'index' ? 'btn-primary' : ''}`}
                    style={{ flex: 1 }}
                    onClick={() => onChange({ clickPinchFinger: 'middle' })}
                  >
                    中指＋拇指
                  </button>
                  <button
                    id="btn-click-index"
                    type="button"
                    className={`btn btn-sm ${config.clickPinchFinger === 'index' ? 'btn-primary' : ''}`}
                    style={{ flex: 1 }}
                    onClick={() => onChange({ clickPinchFinger: 'index' })}
                  >
                    食指＋拇指 (VP)
                  </button>
                </div>
                <label style={{ display: 'flex', gap: 6, alignItems: 'center', fontSize: 11, marginTop: 6 }}>
                  <input
                    id="chk-pinch-buttons"
                    type="checkbox"
                    checked={config.pinchButtonsInSkeletalMode}
                    onChange={(e) => onChange({ pinchButtonsInSkeletalMode: e.target.checked })}
                  />
                  純骨架模式也送出捏合按鍵（主鍵 / 無名指點按=A / 小指=B / 無名指捏住拖曳=搖桿）
                </label>
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>捏合觸發距離閾值</span>
                  <span className="slider-val">{config.pinchActivateMm} mm</span>
                </div>
                <input
                  id="slider-pinch-mm"
                  type="range"
                  min={12}
                  max={40}
                  step={1}
                  value={config.pinchActivateMm}
                  onChange={(e) =>
                    onChange({
                      pinchActivateMm: Number(e.target.value),
                      pinchReleaseMm: Number(e.target.value) + 10,
                    })
                  }
                />
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>防誤觸：主指需比另一指更靠近拇指</span>
                  <span className="slider-val">{config.clickExclusiveMarginMm} mm</span>
                </div>
                <input
                  id="slider-click-margin"
                  type="range"
                  min={0}
                  max={25}
                  step={1}
                  value={config.clickExclusiveMarginMm}
                  onChange={(e) => onChange({ clickExclusiveMarginMm: Number(e.target.value) })}
                />
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>防誤觸：按住多久才算按下</span>
                  <span className="slider-val">{config.clickHoldMs} ms</span>
                </div>
                <input
                  id="slider-click-hold"
                  type="range"
                  min={0}
                  max={200}
                  step={5}
                  value={config.clickHoldMs}
                  onChange={(e) => onChange({ clickHoldMs: Number(e.target.value) })}
                />
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>手腕基準俯仰角偏移 (Wrist Pitch Offset)</span>
                  <span className="slider-val">{config.wristPitchOffsetDeg}°</span>
                </div>
                <input
                  id="slider-wrist-pitch"
                  type="range"
                  min={-35}
                  max={35}
                  step={1}
                  value={config.wristPitchOffsetDeg}
                  onChange={(e) => onChange({ wristPitchOffsetDeg: Number(e.target.value) })}
                />
              </div>

              <div style={{ display: 'flex', gap: 6 }}>
                <button
                  id="btn-export-json"
                  type="button"
                  className="btn btn-sm"
                  style={{ flex: 1 }}
                  onClick={handleExportConfig}
                >
                  <Download size={13} /> 匯出參數 JSON
                </button>
                <button
                  id="btn-reset-params"
                  type="button"
                  className="btn btn-sm"
                  onClick={onResetDefaults}
                >
                  <RotateCcw size={13} /> 重設
                </button>
              </div>
            </div>

            {/* Live 31-Bone Parent-Space Quaternion Inspector */}
            <div className="section-block">
              <div className="section-header">
                <span className="section-title">右手 Parent-Space 骨骼即時四元數</span>
                <span className="cam-tag">
                  {latestFrame?.rightHand.activeCameras ?? 0} 鏡共視
                </span>
              </div>
              <table className="bone-table">
                <thead>
                  <tr>
                    <th>Bone (#0..30)</th>
                    <th>Local Quat (x,y,z,w)</th>
                  </tr>
                </thead>
                <tbody>
                  {INSPECTED_BONES.map((bIdx) => {
                    const b = latestFrame?.rightHand.bones[bIdx];
                    const q = b?.orientation ?? [0, 0, 0, 1];
                    return (
                      <tr key={bIdx}>
                        <td>
                          #{bIdx} {STEAMVR_BONE_NAMES[bIdx]}
                        </td>
                        <td>
                          {q[0].toFixed(2)}, {q[1].toFixed(2)}, {q[2].toFixed(2)},{' '}
                          {q[3].toFixed(2)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </>
        )}

        {tab === 'output' && (
          <>
            <div className="section-block">
              <div className="section-header">
                <span className="section-title">
                  <Radio size={14} /> 本機 SteamVR / Trinus 橋接連線
                </span>
                <span className="cam-tag primary">
                  {bridgeStatus === 'connected' ? `${bridgeHz} Hz 傳輸中` : '未連線'}
                </span>
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>本機二進位 Relay WebSocket 位址</span>
                  <span className="slider-val">2092 B/frame</span>
                </div>
                <input
                  id="input-steamvr-ws"
                  type="text"
                  value={config.steamvrWsUrl}
                  onChange={(e) => onChange({ steamvrWsUrl: e.target.value })}
                />
              </div>

              {bridgeStatus === 'connected' ? (
                <button
                  id="btn-disconnect-bridge"
                  type="button"
                  className="btn"
                  onClick={onDisconnectBridge}
                >
                  中斷 SteamVR 本機橋接
                </button>
              ) : (
                <button
                  id="btn-connect-bridge"
                  type="button"
                  className="btn btn-primary"
                  onClick={onConnectBridge}
                >
                  連線至本機 SteamVR 橋接器
                </button>
              )}

              <div className="hint-box">
                <strong>Windows 本機一鍵連線：</strong>執行{' '}
                <code>native/pc-local-relay/start_relay.bat</code> 會同時啟動{' '}
                <code>ws://127.0.0.1:8765</code> 共享記憶體橋接與本機{' '}
                <code>http://127.0.0.1:5173</code> 調試台。
                {typeof window !== 'undefined' &&
                  window.location.protocol === 'https:' &&
                  bridgeStatus === 'disconnected' && (
                    <div style={{ marginTop: 6, color: 'var(--accent-amber)' }}>
                      提示：你目前在 HTTPS 雲端沙盒 (如 AI Studio 預覽框) 內，瀏覽器預設會攔截連往本機的未加密{' '}
                      <code>ws://127.0.0.1</code>。在 AI Studio 改完參數同步 GitHub 後，直接打開本機{' '}
                      <code>http://127.0.0.1:5173</code> 即可零阻擋直連 SteamVR！
                    </div>
                  )}
              </div>
            </div>

            <div className="section-block">
              <div className="section-header">
                <span className="section-title">手部輸入與全身 Tracker 模式</span>
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>SteamVR 手部輸入協定 (仿 Apple Vision Pro)</span>
                </div>
                <select
                  id="select-hand-mode"
                  value={config.handTrackingMode}
                  onChange={(e) =>
                    onChange({
                      handTrackingMode: e.target.value as
                        | 'pure_skeletal_full'
                        | 'legacy_controller_emulation',
                    })
                  }
                >
                  <option value="pure_skeletal_full">
                    Pure Skeletal (VRSkeletalTracking_Full 五指骨骼直通)
                  </option>
                  <option value="legacy_controller_emulation">
                    Legacy Controller (舊遊戲捏合轉 Trigger / 空中搖桿)
                  </option>
                </select>
              </div>

              <div className="slider-field">
                <div className="slider-label-row">
                  <span>全身追蹤虛擬 Vive Tracker 數量</span>
                </div>
                <select
                  id="select-fbt-mode"
                  value={config.fbtTrackerMode}
                  onChange={(e) =>
                    onChange({
                      fbtTrackerMode: e.target.value as '3_point' | '5_point' | '7_point',
                    })
                  }
                >
                  <option value="3_point">標準 3 點 FBT (腰 + 左右腳)</option>
                  <option value="5_point">進階 5 點 FBT (腰 + 雙腳 + 雙手肘)</option>
                  <option value="7_point">完整 7 點 FBT (腰 + 雙腳 + 雙膝 + 雙肘)</option>
                </select>
              </div>

              <div className="toggle-row">
                <span>順便將頭部 XYZ 餵給 Trinus (升級 6DoF 頭顯)</span>
                <Switch
                  id="switch-trinus-6dof"
                  checked={config.enableTrinusHead6DoF}
                  onToggle={() =>
                    onChange({ enableTrinusHead6DoF: !config.enableTrinusHead6DoF })
                  }
                />
              </div>
            </div>
          </>
        )}

        {tab === 'guide' && (
          <div className="section-block">
            <div className="section-title">
              <CheckCircle2 size={14} /> AI Studio 調試與 SteamVR 啟動流程
            </div>
            <div className="hint-box">
              <strong>1. 在 Google AI Studio 打開本 App：</strong>
              <br />
              進入 Google AI Studio ➔ <strong>Build</strong> ➔ 點選 <code>+</code> ➔{' '}
              <code>Import from GitHub</code> 匯入本專案，即可在右側預覽視窗即時開啟 Anker C300
              並調校所有 31 指骨滑桿。
            </div>
            <div className="hint-box">
              <strong>2. 安裝自製 SteamVR C++ 31指骨 + FBT 驅動：</strong>
              <br />
              在 Windows 執行倉庫內的安裝腳本註冊驅動並啟用多驅動並存：
            </div>
            <div className="code-snippet">{`cd native/steamvr-driver/scripts\ninstall_driver.bat`}</div>
            <div className="hint-box">
              <strong>3. 啟動本機共享記憶體 Relay 與手機雙鏡端：</strong>
              <br />
              執行 <code>native/pc-local-relay/start_relay.bat</code>，並在手機開啟{' '}
              <code>android-dualcam-sender</code> 將手機架在距離 Anker C300 約 60～80cm
              的左前方對準胸前，即可達成三鏡立體五指直通！
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};
