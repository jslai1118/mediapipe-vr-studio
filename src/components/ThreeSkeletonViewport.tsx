import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { buildCameraSet } from '../fusion/multiViewDLT';
import {
  SolvedHand,
  SolvedVRFrame,
  STEAMVR_BONE_PARENTS,
  StudioTuningConfig,
} from '../types/vr';

export type ViewportPreset = 'full_body' | 'left_hand' | 'right_hand' | 'top_down';

interface Props {
  frameRef: React.MutableRefObject<SolvedVRFrame | null>;
  config: StudioTuningConfig;
  preset: ViewportPreset;
  showBoneAxes: boolean;
  showCameraCones: boolean;
}

const POSE_EDGES: [number, number][] = [
  [11, 12], // shoulders
  [11, 13],
  [13, 15], // left arm
  [12, 14],
  [14, 16], // right arm
  [11, 23],
  [12, 24], // torso
  [23, 24], // hips
  [23, 25],
  [25, 27],
  [27, 29],
  [29, 31],
  [27, 31], // left leg & foot
  [24, 26],
  [26, 28],
  [28, 30],
  [30, 32],
  [28, 32], // right leg & foot
  [0, 7],
  [0, 8], // head
];

export const ThreeSkeletonViewport: React.FC<Props> = ({
  frameRef,
  config,
  preset,
  showBoneAxes,
  showCameraCones,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const presetRef = useRef<ViewportPreset>(preset);
  const configRef = useRef<StudioTuningConfig>(config);
  const flagsRef = useRef({ showBoneAxes, showCameraCones });

  presetRef.current = preset;
  configRef.current = config;
  flagsRef.current = { showBoneAxes, showCameraCones };

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const scene = new THREE.Scene();

    const camera = new THREE.PerspectiveCamera(
      46,
      container.clientWidth / Math.max(1, container.clientHeight),
      0.01,
      25
    );
    camera.position.set(0.75, 1.45, -1.65);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 1.05, -0.05);
    controlsRef.current = controls;

    // Subtle ambient + directional lighting
    scene.add(new THREE.AmbientLight(0xffffff, 0.85));
    const dirLight = new THREE.DirectionalLight(0xffffff, 0.9);
    dirLight.position.set(1.5, 3, -2);
    scene.add(dirLight);

    // Subtle floor calibration rings (0.5m, 1.0m) + SteamVR forward arrow (-Z)
    const floorGroup = new THREE.Group();
    for (const radius of [0.45, 0.95]) {
      const ringGeo = new THREE.RingGeometry(radius - 0.004, radius, 64);
      ringGeo.rotateX(-Math.PI / 2);
      const ringMat = new THREE.MeshBasicMaterial({
        color: 0x334155,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.45,
      });
      floorGroup.add(new THREE.Mesh(ringGeo, ringMat));
    }
    const forwardArrow = new THREE.ArrowHelper(
      new THREE.Vector3(0, 0, -1),
      new THREE.Vector3(0, 0.003, 0),
      0.42,
      0x14b8a6,
      0.07,
      0.04
    );
    floorGroup.add(forwardArrow);
    scene.add(floorGroup);

    // Body skeleton line segments
    const bodyLineGeo = new THREE.BufferGeometry();
    const bodyPositions = new Float32Array(POSE_EDGES.length * 2 * 3);
    bodyLineGeo.setAttribute('position', new THREE.BufferAttribute(bodyPositions, 3));
    const bodyLineMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.65 });
    const bodyLines = new THREE.LineSegments(bodyLineGeo, bodyLineMat);
    scene.add(bodyLines);

    // Body joint spheres (33)
    const jointSphereGeo = new THREE.SphereGeometry(0.013, 10, 10);
    const jointSphereMat = new THREE.MeshStandardMaterial({ color: 0x7dd3fc, roughness: 0.35 });
    const bodySpheres: THREE.Mesh[] = Array.from({ length: 33 }, () => {
      const m = new THREE.Mesh(jointSphereGeo, jointSphereMat);
      scene.add(m);
      return m;
    });

    // 7 Virtual Vive Tracker Pucks + RGB Orientation Gizmos
    const trackerGroup = new THREE.Group();
    const puckGeo = new THREE.CylinderGeometry(0.036, 0.042, 0.018, 16);
    puckGeo.rotateX(Math.PI / 2);
    const puckMat = new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      roughness: 0.3,
      metalness: 0.3,
    });
    const trackerNodes = Array.from({ length: 7 }, () => {
      const g = new THREE.Group();
      const mesh = new THREE.Mesh(puckGeo, puckMat);
      const axes = new THREE.AxesHelper(0.085);
      g.add(mesh);
      g.add(axes);
      trackerGroup.add(g);
      return g;
    });
    scene.add(trackerGroup);

    // Left & Right 31-Bone SteamVR Hands (bones 0..25 skinning/tips + optional local axes)
    const buildHandVisuals = (primaryHex: number) => {
      const group = new THREE.Group();
      const boneIndices: [number, number][] = [];
      for (let b = 1; b <= 25; b++) {
        const p = STEAMVR_BONE_PARENTS[b];
        if (p >= 1) boneIndices.push([p, b]);
      }

      const lineGeo = new THREE.BufferGeometry();
      const linePos = new Float32Array(boneIndices.length * 2 * 3);
      lineGeo.setAttribute('position', new THREE.BufferAttribute(linePos, 3));
      const lineMat = new THREE.LineBasicMaterial({ color: primaryHex });
      const lines = new THREE.LineSegments(lineGeo, lineMat);
      group.add(lines);

      const nodeGeo = new THREE.SphereGeometry(0.0048, 10, 10);
      const metaMat = new THREE.MeshStandardMaterial({ color: 0xfbbf24 }); // Highlight synthesized metacarpals & tips
      const stdMat = new THREE.MeshStandardMaterial({ color: primaryHex });

      const joints: THREE.Mesh[] = [];
      const axesList: THREE.AxesHelper[] = [];

      for (let b = 0; b < 31; b++) {
        const isMetaOrAux =
          b === 6 || b === 11 || b === 16 || b === 21 || b >= 26;
        const m = new THREE.Mesh(nodeGeo, isMetaOrAux ? metaMat : stdMat);
        if (b >= 26) m.scale.setScalar(0.65);
        group.add(m);
        joints.push(m);

        const ax = new THREE.AxesHelper(0.014);
        ax.visible = false;
        group.add(ax);
        axesList.push(ax);
      }

      // Pinch contact indicator line (Thumb3 tip -> Index4 tip)
      const pinchGeo = new THREE.BufferGeometry();
      pinchGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
      const pinchMat = new THREE.LineBasicMaterial({ color: 0xf59e0b });
      const pinchLine = new THREE.Line(pinchGeo, pinchMat);
      group.add(pinchLine);

      scene.add(group);
      return { group, lines, boneIndices, joints, axesList, pinchLine, pinchMat };
    };

    const leftHandVis = buildHandVisuals(0x14b8a6);
    const rightHandVis = buildHandVisuals(0x38bdf8);

    // 3 Camera Rig Pyramids & Optical Axis Rays
    const camRigGroup = new THREE.Group();
    const camColors = [0x14b8a6, 0x38bdf8, 0xf59e0b];
    const camVisuals = camColors.map((hex) => {
      const g = new THREE.Group();
      const box = new THREE.Mesh(
        new THREE.BoxGeometry(0.06, 0.036, 0.04),
        new THREE.MeshStandardMaterial({ color: hex })
      );
      g.add(box);

      const rayGeo = new THREE.BufferGeometry();
      rayGeo.setAttribute(
        'position',
        new THREE.BufferAttribute(new Float32Array([0, 0, 0, 0, 0, 1.8]), 3)
      );
      const rayLine = new THREE.Line(
        rayGeo,
        new THREE.LineBasicMaterial({ color: hex, transparent: true, opacity: 0.32 })
      );
      g.add(rayLine);
      camRigGroup.add(g);
      return g;
    });
    scene.add(camRigGroup);

    const updateHandMesh = (vis: ReturnType<typeof buildHandVisuals>, hand: SolvedHand) => {
      vis.group.visible = hand.tracked;
      if (!hand.tracked) return;

      const arr = vis.lines.geometry.attributes.position.array as Float32Array;
      vis.boneIndices.forEach(([p, c], idx) => {
        const bp = hand.bones[p].worldPosition;
        const bc = hand.bones[c].worldPosition;
        const base = idx * 6;
        arr[base] = bp[0];
        arr[base + 1] = bp[1];
        arr[base + 2] = bp[2];
        arr[base + 3] = bc[0];
        arr[base + 4] = bc[1];
        arr[base + 5] = bc[2];
      });
      vis.lines.geometry.attributes.position.needsUpdate = true;

      for (let b = 0; b < 31; b++) {
        const bone = hand.bones[b];
        const m = vis.joints[b];
        m.visible = b < 26 || flagsRef.current.showBoneAxes;
        m.position.set(bone.worldPosition[0], bone.worldPosition[1], bone.worldPosition[2]);

        const ax = vis.axesList[b];
        ax.visible = flagsRef.current.showBoneAxes && b >= 1 && b <= 25;
        if (ax.visible) {
          ax.position.copy(m.position);
          ax.quaternion.set(
            bone.worldOrientation[0],
            bone.worldOrientation[1],
            bone.worldOrientation[2],
            bone.worldOrientation[3]
          );
        }
      }

      const pArr = vis.pinchLine.geometry.attributes.position.array as Float32Array;
      const tTip = hand.bones[5].worldPosition;
      const clickTipIdx = configRef.current.clickPinchFinger === 'index' ? 10 : 15;
      const cTip = hand.bones[clickTipIdx].worldPosition;
      pArr[0] = tTip[0];
      pArr[1] = tTip[1];
      pArr[2] = tTip[2];
      pArr[3] = cTip[0];
      pArr[4] = cTip[1];
      pArr[5] = cTip[2];
      vis.pinchLine.geometry.attributes.position.needsUpdate = true;
      vis.pinchMat.color.setHex(hand.pinch.clickPressed ? 0xf59e0b : 0x475569);
    };

    let animId = 0;
    const renderLoop = () => {
      animId = requestAnimationFrame(renderLoop);
      const frame = frameRef.current;

      // Update 3-camera visual cones
      camRigGroup.visible = flagsRef.current.showCameraCones;
      if (camRigGroup.visible) {
        const cals = buildCameraSet(configRef.current);
        cals.forEach((cal, idx) => {
          const node = camVisuals[idx];
          if (!node) return;
          node.position.set(cal.position[0], cal.position[1], cal.position[2]);
          node.lookAt(cal.lookAt[0], cal.lookAt[1], cal.lookAt[2]);
        });
      }

      if (frame) {
        // Update 33 body landmarks
        const b33 = frame.bodyJoints33;
        for (let i = 0; i < 33; i++) {
          bodySpheres[i].position.set(b33[i][0], b33[i][1], b33[i][2]);
        }

        const bPos = bodyLines.geometry.attributes.position.array as Float32Array;
        POSE_EDGES.forEach(([a, b], idx) => {
          const base = idx * 6;
          bPos[base] = b33[a][0];
          bPos[base + 1] = b33[a][1];
          bPos[base + 2] = b33[a][2];
          bPos[base + 3] = b33[b][0];
          bPos[base + 4] = b33[b][1];
          bPos[base + 5] = b33[b][2];
        });
        bodyLines.geometry.attributes.position.needsUpdate = true;

        // Update 7 FBT Virtual Vive Trackers
        frame.trackers.forEach((tr, idx) => {
          const node = trackerNodes[idx];
          if (!node) return;
          node.visible = tr.enabled && tr.tracked;
          node.position.set(tr.position[0], tr.position[1], tr.position[2]);
          node.quaternion.set(
            tr.orientation[0],
            tr.orientation[1],
            tr.orientation[2],
            tr.orientation[3]
          );
        });

        // Update Left & Right 31-bone Hands (offset visually by HMD head pos when phone is mounted on headset)
        const hOff: [number, number, number] = frame.handsHeadRelative
          ? frame.headPosition6DoF
          : [0, 0, 0];
        leftHandVis.group.position.set(hOff[0], hOff[1], hOff[2]);
        rightHandVis.group.position.set(hOff[0], hOff[1], hOff[2]);
        updateHandMesh(leftHandVis, frame.leftHand);
        updateHandMesh(rightHandVis, frame.rightHand);

        // Smoothly follow hand closeup target when in left_hand or right_hand preset
        if (presetRef.current === 'left_hand' && frame.leftHand.tracked) {
          const w = frame.leftHand.bones[9].worldPosition;
          controls.target.lerp(new THREE.Vector3(w[0] + hOff[0], w[1] + hOff[1], w[2] + hOff[2]), 0.14);
        } else if (presetRef.current === 'right_hand' && frame.rightHand.tracked) {
          const w = frame.rightHand.bones[9].worldPosition;
          controls.target.lerp(new THREE.Vector3(w[0] + hOff[0], w[1] + hOff[1], w[2] + hOff[2]), 0.14);
        }
      }

      controls.update();
      renderer.render(scene, camera);
    };

    renderLoop();

    const onResize = () => {
      if (!container) return;
      camera.aspect = container.clientWidth / Math.max(1, container.clientHeight);
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    };
    window.addEventListener('resize', onResize);

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener('resize', onResize);
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentElement === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [frameRef]);

  // Apply camera view preset transitions
  useEffect(() => {
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    const frame = frameRef.current;
    if (!cam || !ctrl) return;

    if (preset === 'full_body') {
      cam.position.set(0.75, 1.42, -1.68);
      ctrl.target.set(0, 1.02, -0.05);
    } else if (preset === 'left_hand') {
      const p = frame?.leftHand.basePosition ?? [-0.22, 1.18, -0.28];
      cam.position.set(p[0] - 0.18, p[1] + 0.12, p[2] - 0.30);
      ctrl.target.set(p[0], p[1] + 0.04, p[2]);
    } else if (preset === 'right_hand') {
      const p = frame?.rightHand.basePosition ?? [0.22, 1.18, -0.28];
      cam.position.set(p[0] + 0.18, p[1] + 0.12, p[2] - 0.30);
      ctrl.target.set(p[0], p[1] + 0.04, p[2]);
    } else if (preset === 'top_down') {
      cam.position.set(0, 2.95, -0.85);
      ctrl.target.set(0, 0.9, -0.55);
    }
    ctrl.update();
  }, [preset, frameRef]);

  return <div id="three-skeleton-viewport" className="viewport-canvas-mount" ref={mountRef} />;
};
