#!/usr/bin/env python3
"""
MediaPipe VR Studio — Standalone Native Windows Desktop App (No Web Browser Required)
"""

import sys
import time


def run_selftest() -> int:
    from math_kinematics import (
        FullBodyTrackerSolver,
        MultiCameraFusionEngine,
        SteamVRHand31Solver,
        StudioConfig,
        generate_simulator_hands,
        pack_shared_vr_packet,
    )
    from pc_vision import PCVisionHub
    from phone_receiver import PhoneDualModeReceiver
    from steamvr_manager import SteamVRSharedMemoryBridge
    from version import DISPLAY_VERSION

    print(f"=== MediaPipe VR Studio {DISPLAY_VERSION} --selftest ===")
    cfg = StudioConfig(simulator_mode=True)
    vision = PCVisionHub()
    if not vision.hand_bytes:
        print(f"SELFTEST_FAIL: models missing ({vision.models_error})")
        return 2
    det = vision.get_detector("selftest", with_pose=True)
    if det is None:
        print("SELFTEST_FAIL: failed to initialize MediaPipe HandLandmarker")
        return 3

    rx = PhoneDualModeReceiver(vision)
    rx.start()

    bridge = SteamVRSharedMemoryBridge()
    ls, rs = SteamVRHand31Solver("left"), SteamVRHand31Solver("right")
    fbt = FullBodyTrackerSolver()
    lh_pts, rh_pts = generate_simulator_hands(1000.0, pinch_middle=True)
    lh = ls.solve(lh_pts, 2, cfg, 1000.0)
    rh = rs.solve(rh_pts, 2, cfg, 1000.0)
    trackers, h6 = fbt.solve([(0.0, 1.0, 0.0)] * 33, False, cfg, 1000.0)
    pkt = pack_shared_vr_packet(1, lh, rh, trackers, h6, True, cfg)
    assert len(pkt) == 2092
    assert bridge.write_packet(pkt)
    assert bridge.write_freepie_head_pos(0.12, -0.05, 0.08, 'both')

    time.sleep(0.3)
    rx.stop()
    vision.close()
    bridge.close()
    for arg in sys.argv:
        if arg.startswith("--selftest-out="):
            out_path = arg.split("=", 1)[1]
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(f"SELFTEST_OK {DISPLAY_VERSION}\n")
    print("SELFTEST_OK")
    return 0


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    if "--selftest" in sys.argv:
        sys.exit(run_selftest())

    from app_gui import run_gui
    run_gui()


if __name__ == "__main__":
    main()
