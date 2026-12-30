#!/usr/bin/env python3
"""
MediaPipe VR Studio v2.0 — Standalone Native Windows Desktop App (No Web Browser Required)
"""

import sys
import time


def run_selftest() -> int:
    from math_kinematics import (
        BlindRecenterDetector,
        FullBodyTrackerSolver,
        MultiCameraFusionEngine,
        SteamVRHand31Solver,
        StudioConfig,
        generate_simulator_hands,
        pack_shared_vr_packet,
    )
    from pc_vision import PCVisionHub
    from phone_receiver import PhoneMultiNodeHub
    from steamvr_manager import SteamVRSharedMemoryBridge, get_local_network_info
    from ui_widgets import (
        RoundedMaskCache,
        render_liquid_glass_panel,
        render_placeholder_stage,
        render_third_person_3d_stage,
        stamp_frosted_hud_pill,
    )
    from version import DISPLAY_VERSION

    print(f"=== MediaPipe VR Studio {DISPLAY_VERSION} --selftest ===")
    cfg = StudioConfig(simulator_mode=True)
    # Smoke-test v2.2 Liquid Glass optical shader & rounded stage pipeline (no display required)
    mask_cache = RoundedMaskCache()
    ph_img = mask_cache.apply(render_placeholder_stage(320, 180, "Test", "Sub"), radius=24)
    ph_img = stamp_frosted_hud_pill(ph_img, (16, 140, 160, 168), dot_color="#22C55E")
    lg_img = render_liquid_glass_panel(ph_img, (6, 6, 140, 174), radius=22)
    tp_img = mask_cache.apply(
        render_third_person_3d_stage(320, 180, None, False, (-0.2, 1.1, -0.3), (0.2, 1.1, -0.3), cfg.c300_pos, cfg.desk_pos, False),
        radius=24,
    )
    assert ph_img.size == (320, 180) and lg_img.size == (320, 180) and tp_img.size == (320, 180)
    vision = PCVisionHub()
    if not vision.hand_bytes:
        print(f"SELFTEST_FAIL: models missing ({vision.models_error})")
        return 2
    det = vision.get_detector("selftest", with_hands=True, with_pose=True)
    if det is None:
        print("SELFTEST_FAIL: failed to initialize MediaPipe Hand+Pose Landmarker")
        return 3

    net = get_local_network_info()
    print(f"Network detected: IPs={net.local_ips} GWs={net.gateways}")

    hub = PhoneMultiNodeHub(vision)
    hub.start()

    bridge = SteamVRSharedMemoryBridge()
    fusion = MultiCameraFusionEngine()
    ls, rs = SteamVRHand31Solver("left"), SteamVRHand31Solver("right")
    fbt = FullBodyTrackerSolver()
    rec = BlindRecenterDetector()
    lh_pts, rh_pts = generate_simulator_hands(1000.0, pinch_middle=True)
    lh = ls.solve(lh_pts, 2, cfg, 1000.0)
    rh = rs.solve(rh_pts, 2, cfg, 1000.0)
    rec.update(lh, rh, 1000.0)
    fused = fusion.fuse({}, cfg, 1000.0)
    assert "stereo_fbt" in fused
    trackers, h6 = fbt.solve([(0.0, 1.0, 0.0)] * 33, False, cfg, 1000.0)
    pkt = pack_shared_vr_packet(1, lh, rh, trackers, h6, True, cfg)
    assert len(pkt) == 2092
    assert bridge.write_packet(pkt)
    assert bridge.write_freepie_head_pos(0.12, -0.05, 0.08, "both")

    time.sleep(0.3)
    hub.stop()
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
