import React, { useEffect, useRef } from 'react';
import { CameraObservation, CameraRole, Landmark2D, StudioTuningConfig } from '../types/vr';

interface Props {
  observationsRef: React.MutableRefObject<Map<CameraRole, CameraObservation>>;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  config: StudioTuningConfig;
}

const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const BODY_CONNECTIONS: [number, number][] = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28],
];

export const CameraFeedsPanel: React.FC<Props> = ({
  observationsRef,
  videoRef,
  config,
}) => {
  const c300CanvasRef = useRef<HTMLCanvasElement | null>(null);
  const uwCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const mainCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    let animId = 0;

    const drawOverlay = (
      canvas: HTMLCanvasElement | null,
      obs: CameraObservation | undefined,
      isFoveated: boolean
    ) => {
      if (!canvas) return;
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.clearRect(0, 0, w, h);

      // Foveated zone reticle on Phone Main 78° lens
      if (isFoveated) {
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.25)';
        ctx.setLineDash([4, 4]);
        ctx.strokeRect(w * 0.12, h * 0.12, w * 0.76, h * 0.76);
        ctx.setLineDash([]);
      }

      if (!obs) {
        ctx.fillStyle = 'rgba(148, 163, 184, 0.65)';
        ctx.font = '11px Inter, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText('等待手機雙鏡串流 (ws://127.0.0.1:8766)', w * 0.5, h * 0.52);
        return;
      }

      // Draw Body 2D
      if (obs.pose2D) {
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.55)';
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        for (const [a, b] of BODY_CONNECTIONS) {
          const pa = obs.pose2D[a];
          const pb = obs.pose2D[b];
          if (pa && pb && pa.visibility > 0.2 && pb.visibility > 0.2) {
            ctx.moveTo(pa.u * w, pa.v * h);
            ctx.lineTo(pb.u * w, pb.v * h);
          }
        }
        ctx.stroke();
      }

      const drawHand2D = (lms: Landmark2D[] | null, color: string) => {
        if (!lms) return;
        ctx.strokeStyle = color;
        ctx.lineWidth = isFoveated ? 1.8 : 1.3;
        ctx.beginPath();
        for (const [a, b] of HAND_CONNECTIONS) {
          const pa = lms[a];
          const pb = lms[b];
          if (pa && pb && pa.visibility > 0.15 && pb.visibility > 0.15) {
            ctx.moveTo(pa.u * w, pa.v * h);
            ctx.lineTo(pb.u * w, pb.v * h);
          }
        }
        ctx.stroke();

        ctx.fillStyle = color;
        for (const pt of lms) {
          if (pt.visibility > 0.15) {
            ctx.beginPath();
            ctx.arc(pt.u * w, pt.v * h, isFoveated ? 2.2 : 1.6, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      };

      drawHand2D(obs.leftHand2D, '#14b8a6');
      drawHand2D(obs.rightHand2D, '#f59e0b');
    };

    const tick = () => {
      animId = requestAnimationFrame(tick);
      const map = observationsRef.current;
      drawOverlay(c300CanvasRef.current, map.get('c300_wide'), false);
      drawOverlay(uwCanvasRef.current, map.get('phone_ultrawide'), false);
      drawOverlay(mainCanvasRef.current, map.get('phone_main'), true);
    };

    tick();
    return () => cancelAnimationFrame(animId);
  }, [observationsRef]);

  return (
    <section className="cam-strip" aria-label="三鏡頭即時監看面板">
      {/* Camera 1: PC Anker PowerConf C300 */}
      <div className="cam-card" id="cam-card-c300">
        <div className="cam-card-header">
          <div className="cam-title-wrap">
            <span>Anker C300 (PC)</span>
            <span className="cam-tag primary">115° 廣角 60Hz</span>
          </div>
          <span className="cam-tag">1.0x 基準</span>
        </div>
        <div className="cam-stage">
          <video
            ref={videoRef as React.RefObject<HTMLVideoElement>}
            className="cam-video"
            playsInline
            muted
            style={{ display: config.sourceMode === 'live_camera' ? 'block' : 'none' }}
          />
          <canvas ref={c300CanvasRef} className="cam-overlay-canvas" />
        </div>
      </div>

      {/* Camera 2: Phone Ultra-Wide */}
      <div className="cam-card" id="cam-card-phone-uw">
        <div className="cam-card-header">
          <div className="cam-title-wrap">
            <span>手機超廣角</span>
            <span className="cam-tag">120° 大基線立體</span>
          </div>
          <span className="cam-tag">B={config.baselineMeters.toFixed(2)}m</span>
        </div>
        <div className="cam-stage">
          <canvas ref={uwCanvasRef} className="cam-overlay-canvas" />
        </div>
      </div>

      {/* Camera 3: Phone Main Wide (Foveated Hand Stream) */}
      <div className="cam-card" id="cam-card-phone-main">
        <div className="cam-card-header">
          <div className="cam-title-wrap">
            <span>手機主鏡頭</span>
            <span className="cam-tag foveated">78° 手指特寫</span>
          </div>
          <span className="cam-tag foveated">{config.phoneMainFocalWeight.toFixed(1)}x 權重</span>
        </div>
        <div className="cam-stage">
          <canvas ref={mainCanvasRef} className="cam-overlay-canvas" />
        </div>
      </div>
    </section>
  );
};
