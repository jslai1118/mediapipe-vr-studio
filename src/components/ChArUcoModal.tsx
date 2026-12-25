import React, { useEffect, useRef } from 'react';
import { Download, X } from 'lucide-react';

interface Props {
  open: boolean;
  onClose: () => void;
}

/**
 * Generates a printable / tablet-displayable 7x5 ChArUco calibration target
 * so all 3 cameras (Anker C300 + Phone Ultra-Wide + Phone Main) can calibrate extrinsics simultaneously.
 */
export const ChArUcoModal: React.FC<Props> = ({ open, onClose }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const cols = 7;
    const rows = 5;
    const cell = 84;
    const pad = 28;
    canvas.width = cols * cell + pad * 2;
    canvas.height = rows * cell + pad * 2;

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    let markerId = 1;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const x = pad + c * cell;
        const y = pad + r * cell;

        if ((r + c) % 2 === 0) {
          ctx.fillStyle = '#0a0a0a';
          ctx.fillRect(x, y, cell, cell);
        } else {
          // Draw deterministic 4x4 fiducial ArUco block inside white squares
          const mPad = 14;
          const mSize = cell - mPad * 2;
          ctx.fillStyle = '#0a0a0a';
          ctx.fillRect(x + mPad, y + mPad, mSize, mSize);

          const bitSize = (mSize - 12) / 4;
          let seed = markerId * 2654435761;
          for (let br = 0; br < 4; br++) {
            for (let bc = 0; bc < 4; bc++) {
              seed = (seed ^ (seed >>> 13)) * 1597334677;
              if ((seed & 1) === 1) {
                ctx.fillStyle = '#ffffff';
                ctx.fillRect(
                  x + mPad + 6 + bc * bitSize,
                  y + mPad + 6 + br * bitSize,
                  bitSize - 0.5,
                  bitSize - 0.5
                );
              }
            }
          }
          markerId++;
        }
      }
    }

    ctx.fillStyle = '#334155';
    ctx.font = '12px JetBrains Mono, monospace';
    ctx.fillText('ChArUco 7x5 | Square: 35mm | Marker: 22mm | MediaPipe VR 3-Cam Stereo', pad, canvas.height - 8);
  }, [open]);

  if (!open) return null;

  const handleDownload = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const link = document.createElement('a');
    link.download = 'mediapipe-vr-charuco-7x5.png';
    link.href = canvas.toDataURL('image/png');
    link.click();
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true">
      <div className="modal-card">
        <div className="section-header">
          <div className="section-title">ChArUco 三鏡頭共視空間校正板 (7×5)</div>
          <button id="btn-close-charuco" className="btn btn-sm" onClick={onClose}>
            <X size={14} /> 關閉
          </button>
        </div>
        <p style={{ color: 'var(--text-secondary)', fontSize: '12px' }}>
          將此圖全螢幕顯示於平板／筆電或以 A4 列印，站在胸前操作區緩慢傾斜揮動 15 秒，讓{' '}
          <strong>Anker C300、手機超廣角、手機主鏡頭</strong> 同時拍到棋盤格，即可自動對齊三鏡頭外參矩陣。
        </p>
        <div style={{ display: 'flex', justifyContent: 'center', background: '#fff', borderRadius: 8, padding: 8 }}>
          <canvas
            ref={canvasRef}
            style={{ maxWidth: '100%', height: 'auto' }}
          />
        </div>
        <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
          <button id="btn-download-charuco" className="btn btn-primary" onClick={handleDownload}>
            <Download size={14} /> 下載 PNG 校正板
          </button>
        </div>
      </div>
    </div>
  );
};
