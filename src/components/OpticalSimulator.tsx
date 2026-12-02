import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  Play,
  RotateCcw,
  Trash2,
  Plus,
  Sun,
  Disc,
  Triangle,
  Square,
  Maximize2,
  Sparkles,
  Sliders,
  Eye,
  Info,
  MousePointer2,
} from 'lucide-react';

// ==========================================
// 型定義 (Types)
// ==========================================

type Vec2 = { x: number; y: number };

type LightSourceType = 'laser' | 'beam' | 'point' | 'white';

interface LightSource {
  id: string;
  type: LightSourceType;
  x: number;
  y: number;
  angle: number; // ラジアン
  wavelength: number; // nm (380 - 750)
  rayCount: number;
  spread: number; // ラジアンまたは幅
  intensity: number;
}

type OpticalElementType =
  | 'convex_lens'
  | 'concave_lens'
  | 'prism'
  | 'block'
  | 'semicircle'
  | 'mirror_flat'
  | 'mirror_concave'
  | 'mirror_convex'
  | 'blocker';

interface OpticalElement {
  id: string;
  type: OpticalElementType;
  x: number;
  y: number;
  angle: number; // ラジアン
  width: number;
  height: number;
  ior: number; // 屈折率 (d線 587.6nm 基準)
  dispersion: number; // 分散係数 (コーシーの式 B)
  curvature: number; // 曲率半径 (レンズ・曲面鏡用)
  slitWidth?: number; // 遮光板スリット幅
}

interface RaySegment {
  start: Vec2;
  end: Vec2;
  color: string;
  intensity: number;
  wavelength: number;
}

interface Intersection {
  point: Vec2;
  normal: Vec2;
  t: number;
  element: OpticalElement;
  isReflective: boolean;
  isAbsorber: boolean;
}

// ==========================================
// 物理・数学ユーティリティ (Physics & Math)
// ==========================================

// 波長(nm)からRGB文字列への変換
function wavelengthToColor(wavelength: number, alpha = 1): string {
  let r = 0,
    g = 0,
    b = 0;

  if (wavelength >= 380 && wavelength < 440) {
    r = -(wavelength - 440) / (440 - 380);
    g = 0;
    b = 1;
  } else if (wavelength >= 440 && wavelength < 490) {
    r = 0;
    g = (wavelength - 440) / (490 - 440);
    b = 1;
  } else if (wavelength >= 490 && wavelength < 510) {
    r = 0;
    g = 1;
    b = -(wavelength - 510) / (510 - 490);
  } else if (wavelength >= 510 && wavelength < 580) {
    r = (wavelength - 510) / (580 - 510);
    g = 1;
    b = 0;
  } else if (wavelength >= 580 && wavelength < 645) {
    r = 1;
    g = -(wavelength - 645) / (645 - 580);
    b = 0;
  } else if (wavelength >= 645 && wavelength <= 780) {
    r = 1;
    g = 0;
    b = 0;
  }

  // 端の減衰
  let factor = 1.0;
  if (wavelength >= 380 && wavelength < 420) {
    factor = 0.3 + (0.7 * (wavelength - 380)) / (420 - 380);
  } else if (wavelength > 700 && wavelength <= 780) {
    factor = 0.3 + (0.7 * (780 - wavelength)) / (780 - 700);
  }

  const R = Math.round(255 * Math.pow(r * factor, 0.8));
  const G = Math.round(255 * Math.pow(g * factor, 0.8));
  const B = Math.round(255 * Math.pow(b * factor, 0.8));

  return `rgba(${R}, ${G}, ${B}, ${alpha})`;
}

// コーシーの分散式による波長別屈折率
function getEffectiveIOR(baseIOR: number, dispersion: number, wavelengthNm: number): number {
  const lambdaUm = wavelengthNm / 1000;
  const refLambdaUm = 0.5876; // d線
  return baseIOR + dispersion * (1 / (lambdaUm * lambdaUm) - 1 / (refLambdaUm * refLambdaUm));
}

// ベクトル演算
const vecAdd = (a: Vec2, b: Vec2): Vec2 => ({ x: a.x + b.x, y: a.y + b.y });
const vecSub = (a: Vec2, b: Vec2): Vec2 => ({ x: a.x - b.x, y: a.y - b.y });
const vecScale = (v: Vec2, s: number): Vec2 => ({ x: v.x * s, y: v.y * s });
const vecDot = (a: Vec2, b: Vec2): number => a.x * b.x + a.y * b.y;
const vecLen = (v: Vec2): number => Math.hypot(v.x, v.y);
const vecNorm = (v: Vec2): Vec2 => {
  const l = vecLen(v);
  return l > 1e-9 ? { x: v.x / l, y: v.y / l } : { x: 0, y: 0 };
};
const vecRotate = (v: Vec2, angle: number): Vec2 => ({
  x: v.x * Math.cos(angle) - v.y * Math.sin(angle),
  y: v.x * Math.sin(angle) + v.y * Math.cos(angle),
});

// 線分と光線の交差判定
function intersectRaySegment(origin: Vec2, dir: Vec2, p1: Vec2, p2: Vec2): { t: number; normal: Vec2 } | null {
  const v1 = vecSub(origin, p1);
  const v2 = vecSub(p2, p1);
  const v3 = { x: -dir.y, y: dir.x };

  const dot = vecDot(v2, v3);
  if (Math.abs(dot) < 1e-9) return null;

  const t1 = (v2.x * v1.y - v2.y * v1.x) / dot;
  const t2 = vecDot(v1, v3) / dot;

  if (t1 > 1e-4 && t2 >= 0 && t2 <= 1) {
    const tangent = vecNorm(v2);
    const normal = { x: -tangent.y, y: tangent.x };
    return { t: t1, normal };
  }
  return null;
}

// 円弧と光線の交差判定
function intersectRayArc(
  origin: Vec2,
  dir: Vec2,
  center: Vec2,
  radius: number,
  arcDir: Vec2,
  halfAngle: number
): { t: number; normal: Vec2 } | null {
  const oc = vecSub(origin, center);
  const b = vecDot(oc, dir);
  const c = vecDot(oc, oc) - radius * radius;
  const disc = b * b - c;
  if (disc < 0) return null;

  const sqrtDisc = Math.sqrt(disc);
  const ts = [-b - sqrtDisc, -b + sqrtDisc];
  let bestT = Infinity;
  let bestNormal: Vec2 = { x: 0, y: 0 };

  for (const t of ts) {
    if (t > 1e-4 && t < bestT) {
      const hit = vecAdd(origin, vecScale(dir, t));
      const toHit = vecNorm(vecSub(hit, center));
      const cosAngle = vecDot(toHit, arcDir);
      if (cosAngle >= Math.cos(halfAngle) - 1e-5) {
        bestT = t;
        bestNormal = toHit;
      }
    }
  }

  return bestT < Infinity ? { t: bestT, normal: bestNormal } : null;
}

// 光学素子の形状境界を取得（ローカル座標からワールド座標へ変換）
function getElementSegmentsAndArcs(el: OpticalElement) {
  const segments: { p1: Vec2; p2: Vec2 }[] = [];
  const arcs: { center: Vec2; radius: number; arcDir: Vec2; halfAngle: number }[] = [];

  const toWorld = (local: Vec2): Vec2 => vecAdd({ x: el.x, y: el.y }, vecRotate(local, el.angle));
  const dirToWorld = (localDir: Vec2): Vec2 => vecRotate(localDir, el.angle);

  const hw = el.width / 2;
  const hh = el.height / 2;

  if (el.type === 'block') {
    const pts = [
      toWorld({ x: -hw, y: -hh }),
      toWorld({ x: hw, y: -hh }),
      toWorld({ x: hw, y: hh }),
      toWorld({ x: -hw, y: hh }),
    ];
    for (let i = 0; i < 4; i++) {
      segments.push({ p1: pts[i], p2: pts[(i + 1) % 4] });
    }
  } else if (el.type === 'prism') {
    const r = el.width / Math.sqrt(3);
    const pts = [0, 1, 2].map((i) => {
      const a = (i * 2 * Math.PI) / 3 - Math.PI / 2;
      return toWorld({ x: r * Math.cos(a), y: r * Math.sin(a) });
    });
    for (let i = 0; i < 3; i++) {
      segments.push({ p1: pts[i], p2: pts[(i + 1) % 3] });
    }
  } else if (el.type === 'mirror_flat') {
    segments.push({
      p1: toWorld({ x: 0, y: -hh }),
      p2: toWorld({ x: 0, y: hh }),
    });
  } else if (el.type === 'blocker') {
    const slit = Math.min(el.slitWidth || 0, el.height * 0.8);
    if (slit > 2) {
      segments.push({ p1: toWorld({ x: 0, y: -hh }), p2: toWorld({ x: 0, y: -slit / 2 }) });
      segments.push({ p1: toWorld({ x: 0, y: slit / 2 }), p2: toWorld({ x: 0, y: hh }) });
    } else {
      segments.push({ p1: toWorld({ x: 0, y: -hh }), p2: toWorld({ x: 0, y: hh }) });
    }
  } else if (el.type === 'semicircle') {
    const R = hh;
    segments.push({ p1: toWorld({ x: 0, y: -R }), p2: toWorld({ x: 0, y: R }) });
    arcs.push({
      center: toWorld({ x: 0, y: 0 }),
      radius: R,
      arcDir: dirToWorld({ x: 1, y: 0 }),
      halfAngle: Math.PI / 2,
    });
  } else if (el.type === 'convex_lens') {
    const R = Math.max(hh + 10, el.curvature);
    const halfAngle = Math.asin(Math.min(0.98, hh / R));
    const dx = R * Math.cos(halfAngle) - hw * 0.4;
    // 左面
    arcs.push({
      center: toWorld({ x: dx, y: 0 }),
      radius: R,
      arcDir: dirToWorld({ x: -1, y: 0 }),
      halfAngle,
    });
    // 右面
    arcs.push({
      center: toWorld({ x: -dx, y: 0 }),
      radius: R,
      arcDir: dirToWorld({ x: 1, y: 0 }),
      halfAngle,
    });
    // 上下エッジ
    const edgeX = R * Math.cos(halfAngle) - dx;
    segments.push({ p1: toWorld({ x: -edgeX, y: -hh }), p2: toWorld({ x: edgeX, y: -hh }) });
    segments.push({ p1: toWorld({ x: -edgeX, y: hh }), p2: toWorld({ x: edgeX, y: hh }) });
  } else if (el.type === 'concave_lens') {
    const R = Math.max(hh + 10, el.curvature);
    const halfAngle = Math.asin(Math.min(0.98, hh / R));
    const sagitta = R * (1 - Math.cos(halfAngle));
    const centerOffset = hw * 0.3 + R;
    // 左面（凹）
    arcs.push({
      center: toWorld({ x: -centerOffset, y: 0 }),
      radius: R,
      arcDir: dirToWorld({ x: 1, y: 0 }),
      halfAngle,
    });
    // 右面（凹）
    arcs.push({
      center: toWorld({ x: centerOffset, y: 0 }),
      radius: R,
      arcDir: dirToWorld({ x: -1, y: 0 }),
      halfAngle,
    });
    const edgeX = hw * 0.3 + sagitta;
    segments.push({ p1: toWorld({ x: -edgeX, y: -hh }), p2: toWorld({ x: edgeX, y: -hh }) });
    segments.push({ p1: toWorld({ x: -edgeX, y: hh }), p2: toWorld({ x: edgeX, y: hh }) });
  } else if (el.type === 'mirror_concave') {
    const R = Math.max(hh + 10, el.curvature);
    const halfAngle = Math.asin(Math.min(0.98, hh / R));
    arcs.push({
      center: toWorld({ x: -R, y: 0 }),
      radius: R,
      arcDir: dirToWorld({ x: 1, y: 0 }),
      halfAngle,
    });
  } else if (el.type === 'mirror_convex') {
    const R = Math.max(hh + 10, el.curvature);
    const halfAngle = Math.asin(Math.min(0.98, hh / R));
    arcs.push({
      center: toWorld({ x: R, y: 0 }),
      radius: R,
      arcDir: dirToWorld({ x: -1, y: 0 }),
      halfAngle,
    });
  }

  return { segments, arcs };
}

// ==========================================
// プリセット定義 (Presets)
// ==========================================

const PRESETS: Record<string, { name: string; sources: LightSource[]; elements: OpticalElement[] }> = {
  convex_focus: {
    name: '凸レンズの焦点',
    sources: [
      {
        id: 's1',
        type: 'beam',
        x: 120,
        y: 300,
        angle: 0,
        wavelength: 532,
        rayCount: 9,
        spread: 140,
        intensity: 1,
      },
    ],
    elements: [
      {
        id: 'e1',
        type: 'convex_lens',
        x: 420,
        y: 300,
        angle: 0,
        width: 40,
        height: 200,
        ior: 1.52,
        dispersion: 0.004,
        curvature: 180,
      },
    ],
  },
  prism_dispersion: {
    name: 'プリズムによる分光',
    sources: [
      {
        id: 's1',
        type: 'white',
        x: 160,
        y: 340,
        angle: -0.25,
        wavelength: 550,
        rayCount: 15,
        spread: 0,
        intensity: 1,
      },
    ],
    elements: [
      {
        id: 'e1',
        type: 'prism',
        x: 430,
        y: 280,
        angle: 0.05,
        width: 190,
        height: 190,
        ior: 1.65,
        dispersion: 0.018,
        curvature: 150,
      },
    ],
  },
  total_internal_reflection: {
    name: '全反射と光ファイバー',
    sources: [
      {
        id: 's1',
        type: 'laser',
        x: 140,
        y: 300,
        angle: 0.42,
        wavelength: 635,
        rayCount: 1,
        spread: 0,
        intensity: 1,
      },
    ],
    elements: [
      {
        id: 'e1',
        type: 'block',
        x: 480,
        y: 300,
        angle: 0,
        width: 560,
        height: 110,
        ior: 1.58,
        dispersion: 0.005,
        curvature: 150,
      },
    ],
  },
  concave_mirror: {
    name: '凹面鏡の反射',
    sources: [
      {
        id: 's1',
        type: 'beam',
        x: 150,
        y: 300,
        angle: 0,
        wavelength: 470,
        rayCount: 9,
        spread: 150,
        intensity: 1,
      },
    ],
    elements: [
      {
        id: 'e1',
        type: 'mirror_concave',
        x: 680,
        y: 300,
        angle: 0,
        width: 20,
        height: 220,
        ior: 1.5,
        dispersion: 0,
        curvature: 240,
      },
    ],
  },
};

// ==========================================
// メインコンポーネント (Main Component)
// ==========================================

export default function OpticalSimulator() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [sources, setSources] = useState<LightSource[]>(PRESETS.convex_focus.sources);
  const [elements, setElements] = useState<OpticalElement[]>(PRESETS.convex_focus.elements);
  const [selectedId, setSelectedId] = useState<string | null>('e1');
  const [showNormals, setShowNormals] = useState<boolean>(false);
  const [showGrid, setShowGrid] = useState<boolean>(true);
  const [maxBounces, setMaxBounces] = useState<number>(12);

  // ドラッグ操作状態
  const dragState = useRef<{
    mode: 'move' | 'rotate' | null;
    targetId: string | null;
    targetKind: 'source' | 'element' | null;
    offset: Vec2;
  }>({ mode: null, targetId: null, targetKind: null, offset: { x: 0, y: 0 } });

  // 光線追跡エンジン
  const traceRays = useCallback((): RaySegment[] => {
    const segments: RaySegment[] = [];
    const MAX_DIST = 2500;

    const traceSingleRay = (
      origin: Vec2,
      dir: Vec2,
      wavelength: number,
      intensity: number,
      depth: number,
      insideElementId: string | null
    ) => {
      if (depth > maxBounces || intensity < 0.03) return;

      let closest: Intersection | null = null;

      for (const el of elements) {
        const geom = getElementSegmentsAndArcs(el);
        const isReflective =
          el.type === 'mirror_flat' || el.type === 'mirror_concave' || el.type === 'mirror_convex';
        const isAbsorber = el.type === 'blocker';

        for (const seg of geom.segments) {
          const hit = intersectRaySegment(origin, dir, seg.p1, seg.p2);
          if (hit && (!closest || hit.t < closest.t)) {
            closest = {
              point: vecAdd(origin, vecScale(dir, hit.t)),
              normal: hit.normal,
              t: hit.t,
              element: el,
              isReflective,
              isAbsorber,
            };
          }
        }

        for (const arc of geom.arcs) {
          const hit = intersectRayArc(origin, dir, arc.center, arc.radius, arc.arcDir, arc.halfAngle);
          if (hit && (!closest || hit.t < closest.t)) {
            closest = {
              point: vecAdd(origin, vecScale(dir, hit.t)),
              normal: hit.normal,
              t: hit.t,
              element: el,
              isReflective,
              isAbsorber,
            };
          }
        }
      }

      const color = wavelengthToColor(wavelength, Math.min(1, intensity * 0.9));

      if (!closest) {
        segments.push({
          start: origin,
          end: vecAdd(origin, vecScale(dir, MAX_DIST)),
          color,
          intensity,
          wavelength,
        });
        return;
      }

      segments.push({
        start: origin,
        end: closest.point,
        color,
        intensity,
        wavelength,
      });

      if (closest.isAbsorber) return;

      // 法線の向きを入射光と逆向き（表面の外向き）に揃える
      let normal = closest.normal;
      let entering = true;
      if (vecDot(dir, normal) > 0) {
        normal = vecScale(normal, -1);
        entering = false;
      }

      const cosI = -vecDot(dir, normal);
      // 反射ベクトル
      const reflectDir = vecNorm(vecAdd(dir, vecScale(normal, 2 * cosI)));
      const epsOriginReflect = vecAdd(closest.point, vecScale(normal, 0.05));

      if (closest.isReflective) {
        traceSingleRay(epsOriginReflect, reflectDir, wavelength, intensity * 0.96, depth + 1, insideElementId);
        return;
      }

      // 屈折計算（スネルの法則 + フレネル反射）
      const elIOR = getEffectiveIOR(closest.element.ior, closest.element.dispersion, wavelength);
      const n1 = entering ? 1.0 : elIOR;
      const n2 = entering ? elIOR : 1.0;
      const eta = n1 / n2;
      const k = 1 - eta * eta * (1 - cosI * cosI);

      if (k < 0) {
        // 全反射 (Total Internal Reflection)
        traceSingleRay(epsOriginReflect, reflectDir, wavelength, intensity * 0.98, depth + 1, insideElementId);
      } else {
        // フレネル反射率の近似（シュリックの近似）
        const r0 = Math.pow((n1 - n2) / (n1 + n2), 2);
        const reflectance = r0 + (1 - r0) * Math.pow(1 - cosI, 5);

        // 微弱な表面反射光も追跡
        if (reflectance > 0.04) {
          traceSingleRay(
            epsOriginReflect,
            reflectDir,
            wavelength,
            intensity * reflectance,
            depth + 1,
            insideElementId
          );
        }

        // 屈折光
        const refractDir = vecNorm(vecAdd(vecScale(dir, eta), vecScale(normal, eta * cosI - Math.sqrt(k))));
        const epsOriginRefract = vecAdd(closest.point, vecScale(normal, -0.05));
        traceSingleRay(
          epsOriginRefract,
          refractDir,
          wavelength,
          intensity * (1 - reflectance),
          depth + 1,
          entering ? closest.element.id : null
        );
      }
    };

    // 各光源から初期光線を生成
    for (const src of sources) {
      const baseDir = { x: Math.cos(src.angle), y: Math.sin(src.angle) };
      const perpDir = { x: -baseDir.y, y: baseDir.x };

      if (src.type === 'laser') {
        traceSingleRay({ x: src.x, y: src.y }, baseDir, src.wavelength, src.intensity, 0, null);
      } else if (src.type === 'beam') {
        const count = Math.max(1, src.rayCount);
        for (let i = 0; i < count; i++) {
          const frac = count === 1 ? 0 : i / (count - 1) - 0.5;
          const offset = vecScale(perpDir, frac * src.spread);
          traceSingleRay(vecAdd({ x: src.x, y: src.y }, offset), baseDir, src.wavelength, src.intensity, 0, null);
        }
      } else if (src.type === 'point') {
        const count = Math.max(1, src.rayCount);
        for (let i = 0; i < count; i++) {
          const angle = src.angle + (i / count) * Math.PI * 2;
          const dir = { x: Math.cos(angle), y: Math.sin(angle) };
          traceSingleRay({ x: src.x, y: src.y }, dir, src.wavelength, src.intensity * 0.85, 0, null);
        }
      } else if (src.type === 'white') {
        const count = Math.max(5, src.rayCount);
        for (let i = 0; i < count; i++) {
          const wl = 400 + (i / (count - 1)) * 300; // 400nm(紫) 〜 700nm(赤)
          traceSingleRay({ x: src.x, y: src.y }, baseDir, wl, src.intensity * 0.85, 0, null);
        }
      }
    }

    return segments;
  }, [sources, elements, maxBounces]);

  // Canvas 描画処理
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    if (canvas.width !== rect.width * dpr || canvas.height !== rect.height * dpr) {
      canvas.width = rect.width * dpr;
      canvas.height = rect.height * dpr;
    }

    ctx.save();
    ctx.scale(dpr, dpr);

    // 背景
    ctx.fillStyle = '#090d16';
    ctx.fillRect(0, 0, rect.width, rect.height);

    // グリッド線
    if (showGrid) {
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
      ctx.lineWidth = 1;
      const step = 40;
      for (let x = 0; x < rect.width; x += step) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, rect.height);
        ctx.stroke();
      }
      for (let y = 0; y < rect.height; y += step) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(rect.width, y);
        ctx.stroke();
      }
    }

    // 光学素子の描画
    for (const el of elements) {
      const geom = getElementSegmentsAndArcs(el);
      const isSelected = el.id === selectedId;

      ctx.save();
      ctx.lineWidth = isSelected ? 2.5 : 1.8;

      if (el.type === 'blocker') {
        ctx.strokeStyle = isSelected ? '#f87171' : '#64748b';
        ctx.lineWidth = 5;
      } else if (el.type.startsWith('mirror')) {
        ctx.strokeStyle = isSelected ? '#38bdf8' : '#cbd5e1';
        ctx.lineWidth = 3.5;
      } else {
        ctx.strokeStyle = isSelected ? '#38bdf8' : 'rgba(125, 211, 252, 0.65)';
        ctx.fillStyle = 'rgba(56, 189, 248, 0.12)';
      }

      // ガラス内部の塗りつぶし（簡易パス構築）
      if (!el.type.startsWith('mirror') && el.type !== 'blocker') {
        ctx.beginPath();
        if (el.type === 'block' || el.type === 'prism') {
          geom.segments.forEach((s, idx) => {
            if (idx === 0) ctx.moveTo(s.p1.x, s.p1.y);
            ctx.lineTo(s.p2.x, s.p2.y);
          });
          ctx.closePath();
          ctx.fill();
        } else if (el.type === 'semicircle' && geom.arcs[0]) {
          const arc = geom.arcs[0];
          const baseAngle = Math.atan2(arc.arcDir.y, arc.arcDir.x);
          ctx.arc(arc.center.x, arc.center.y, arc.radius, baseAngle - arc.halfAngle, baseAngle + arc.halfAngle);
          ctx.closePath();
          ctx.fill();
        }
      }

      // 輪郭線（線分・円弧）の描画
      for (const s of geom.segments) {
        ctx.beginPath();
        ctx.moveTo(s.p1.x, s.p1.y);
        ctx.lineTo(s.p2.x, s.p2.y);
        ctx.stroke();
      }

      for (const arc of geom.arcs) {
        const baseAngle = Math.atan2(arc.arcDir.y, arc.arcDir.x);
        ctx.beginPath();
        ctx.arc(arc.center.x, arc.center.y, arc.radius, baseAngle - arc.halfAngle, baseAngle + arc.halfAngle);
        ctx.stroke();
      }

      // 選択中の回転ハンドル描画
      if (isSelected) {
        const handlePos = vecAdd({ x: el.x, y: el.y }, vecRotate({ x: 0, y: -el.height / 2 - 28 }, el.angle));
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(el.x, el.y);
        ctx.lineTo(handlePos.x, handlePos.y);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = '#0ea5e9';
        ctx.beginPath();
        ctx.arc(handlePos.x, handlePos.y, 6, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.restore();
    }

    // 光線の描画（加算合成で光の重なりを表現）
    const rays = traceRays();
    ctx.save();
    ctx.globalCompositeOperation = 'screen';

    for (const ray of rays) {
      // グロー効果
      ctx.strokeStyle = ray.color;
      ctx.lineWidth = 4.5;
      ctx.globalAlpha = 0.22 * ray.intensity;
      ctx.beginPath();
      ctx.moveTo(ray.start.x, ray.start.y);
      ctx.lineTo(ray.end.x, ray.end.y);
      ctx.stroke();

      // コア光線
      ctx.lineWidth = 1.8;
      ctx.globalAlpha = 0.92 * ray.intensity;
      ctx.beginPath();
      ctx.moveTo(ray.start.x, ray.start.y);
      ctx.lineTo(ray.end.x, ray.end.y);
      ctx.stroke();

      // 交点と法線の可視化オプション
      if (showNormals && vecLen(vecSub(ray.end, ray.start)) < 2000) {
        ctx.fillStyle = '#fbbf24';
        ctx.globalAlpha = 0.8;
        ctx.beginPath();
        ctx.arc(ray.end.x, ray.end.y, 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();

    // 光源の描画
    for (const src of sources) {
      const isSelected = src.id === selectedId;
      ctx.save();
      ctx.translate(src.x, src.y);
      ctx.rotate(src.angle);

      // 本体
      ctx.fillStyle = isSelected ? '#1e293b' : '#0f172a';
      ctx.strokeStyle = isSelected ? '#38bdf8' : '#94a3b8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.roundRect(-18, -12, 36, 24, 6);
      ctx.fill();
      ctx.stroke();

      // 射出口インジケーター
      ctx.fillStyle = src.type === 'white' ? '#ffffff' : wavelengthToColor(src.wavelength);
      ctx.beginPath();
      ctx.arc(14, 0, 4, 0, Math.PI * 2);
      ctx.fill();

      ctx.restore();

      // 選択中の回転ハンドル
      if (isSelected) {
        const handlePos = vecAdd({ x: src.x, y: src.y }, vecRotate({ x: 42, y: 0 }, src.angle));
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(src.x, src.y);
        ctx.lineTo(handlePos.x, handlePos.y);
        ctx.stroke();

        ctx.fillStyle = '#0ea5e9';
        ctx.beginPath();
        ctx.arc(handlePos.x, handlePos.y, 6, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    ctx.restore();
  }, [sources, elements, selectedId, showGrid, showNormals, traceRays]);

  // マウス操作ハンドラ
  const getCanvasPos = (e: React.MouseEvent<HTMLCanvasElement>): Vec2 => {
    const rect = e.currentTarget.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pos = getCanvasPos(e);

    // 1. 選択中オブジェクトの回転ハンドル判定
    const selSrc = sources.find((s) => s.id === selectedId);
    if (selSrc) {
      const handlePos = vecAdd({ x: selSrc.x, y: selSrc.y }, vecRotate({ x: 42, y: 0 }, selSrc.angle));
      if (vecLen(vecSub(pos, handlePos)) < 12) {
        dragState.current = { mode: 'rotate', targetId: selSrc.id, targetKind: 'source', offset: { x: 0, y: 0 } };
        return;
      }
    }

    const selEl = elements.find((el) => el.id === selectedId);
    if (selEl) {
      const handlePos = vecAdd({ x: selEl.x, y: selEl.y }, vecRotate({ x: 0, y: -selEl.height / 2 - 28 }, selEl.angle));
      if (vecLen(vecSub(pos, handlePos)) < 12) {
        dragState.current = { mode: 'rotate', targetId: selEl.id, targetKind: 'element', offset: { x: 0, y: 0 } };
        return;
      }
    }

    // 2. 光源のクリック判定
    for (let i = sources.length - 1; i >= 0; i--) {
      const src = sources[i];
      if (vecLen(vecSub(pos, { x: src.x, y: src.y })) < 24) {
        setSelectedId(src.id);
        dragState.current = {
          mode: 'move',
          targetId: src.id,
          targetKind: 'source',
          offset: vecSub(pos, { x: src.x, y: src.y }),
        };
        return;
      }
    }

    // 3. 光学素子のクリック判定
    for (let i = elements.length - 1; i >= 0; i--) {
      const el = elements[i];
      const local = vecRotate(vecSub(pos, { x: el.x, y: el.y }), -el.angle);
      const hitW = Math.max(el.width / 2, 24);
      const hitH = Math.max(el.height / 2, 24);
      if (Math.abs(local.x) <= hitW && Math.abs(local.y) <= hitH) {
        setSelectedId(el.id);
        dragState.current = {
          mode: 'move',
          targetId: el.id,
          targetKind: 'element',
          offset: vecSub(pos, { x: el.x, y: el.y }),
        };
        return;
      }
    }

    setSelectedId(null);
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const { mode, targetId, targetKind, offset } = dragState.current;
    if (!mode || !targetId || !targetKind) return;

    const pos = getCanvasPos(e);

    if (targetKind === 'source') {
      setSources((prev) =>
        prev.map((s) => {
          if (s.id !== targetId) return s;
          if (mode === 'move') {
            return { ...s, x: pos.x - offset.x, y: pos.y - offset.y };
          } else {
            return { ...s, angle: Math.atan2(pos.y - s.y, pos.x - s.x) };
          }
        })
      );
    } else {
      setElements((prev) =>
        prev.map((el) => {
          if (el.id !== targetId) return el;
          if (mode === 'move') {
            return { ...el, x: pos.x - offset.x, y: pos.y - offset.y };
          } else {
            return { ...el, angle: Math.atan2(pos.y - el.y, pos.x - el.x) + Math.PI / 2 };
          }
        })
      );
    }
  };

  const handleMouseUp = () => {
    dragState.current = { mode: null, targetId: null, targetKind: null, offset: { x: 0, y: 0 } };
  };

  // 素子・光源の追加
  const addSource = (type: LightSourceType) => {
    const id = `s_${Date.now()}`;
    const newSource: LightSource = {
      id,
      type,
      x: 180,
      y: 250 + Math.random() * 100,
      angle: 0,
      wavelength: type === 'white' ? 550 : 532,
      rayCount: type === 'laser' ? 1 : type === 'point' ? 24 : 9,
      spread: 120,
      intensity: 1,
    };
    setSources((prev) => [...prev, newSource]);
    setSelectedId(id);
  };

  const addElement = (type: OpticalElementType) => {
    const id = `e_${Date.now()}`;
    const newEl: OpticalElement = {
      id,
      type,
      x: 450 + (Math.random() - 0.5) * 60,
      y: 300 + (Math.random() - 0.5) * 60,
      angle: 0,
      width: type === 'block' ? 160 : type === 'prism' ? 160 : 40,
      height: 180,
      ior: 1.52,
      dispersion: 0.008,
      curvature: 180,
      slitWidth: 30,
    };
    setElements((prev) => [...prev, newEl]);
    setSelectedId(id);
  };

  const deleteSelected = () => {
    if (!selectedId) return;
    setSources((prev) => prev.filter((s) => s.id !== selectedId));
    setElements((prev) => prev.filter((e) => e.id !== selectedId));
    setSelectedId(null);
  };

  const loadPreset = (key: string) => {
    const preset = PRESETS[key];
    if (!preset) return;
    setSources(preset.sources.map((s) => ({ ...s })));
    setElements(preset.elements.map((e) => ({ ...e })));
    setSelectedId(preset.elements[0]?.id || preset.sources[0]?.id || null);
  };

  const selectedSource = sources.find((s) => s.id === selectedId);
  const selectedElement = elements.find((e) => e.id === selectedId);

  return (
    <div className="flex flex-col h-screen bg-slate-950 text-slate-100 select-none overflow-hidden font-sans">
      {/* ヘッダー / プリセットバー */}
      <header className="flex items-center justify-between px-4 py-2.5 bg-slate-900 border-b border-slate-800 shrink-0">
        <div className="flex items-center gap-2.5">
          <div className="p-1.5 bg-sky-500/20 rounded-lg border border-sky-500/30">
            <Sparkles className="w-5 h-5 text-sky-400" />
          </div>
          <div>
            <h1 className="text-sm font-bold tracking-wide text-slate-100">2D 光学シミュレーター</h1>
            <p className="text-[11px] text-slate-400">スネルの法則・全反射・コーシー分散モデル対応</p>
          </div>
        </div>

        {/* プリセット選択 */}
        <div className="flex items-center gap-1.5 bg-slate-950/60 p-1 rounded-lg border border-slate-800">
          <span className="text-xs text-slate-400 px-2">実験プリセット:</span>
          {Object.entries(PRESETS).map(([key, preset]) => (
            <button
              key={key}
              onClick={() => loadPreset(key)}
              className="px-2.5 py-1 text-xs rounded-md bg-slate-800/80 hover:bg-sky-600/30 hover:text-sky-300 border border-slate-700/70 transition-colors"
            >
              {preset.name}
            </button>
          ))}
        </div>

        {/* 表示オプション */}
        <div className="flex items-center gap-2">
          <button
            onClick={() => setShowGrid(!showGrid)}
            className={`px-2.5 py-1.5 text-xs rounded-md border transition-colors ${
              showGrid
                ? 'bg-sky-500/20 border-sky-500/40 text-sky-300'
                : 'bg-slate-800 border-slate-700 text-slate-400'
            }`}
          >
            グリッド
          </button>
          <button
            onClick={() => setShowNormals(!showNormals)}
            className={`px-2.5 py-1.5 text-xs rounded-md border transition-colors ${
              showNormals
                ? 'bg-amber-500/20 border-amber-500/40 text-amber-300'
                : 'bg-slate-800 border-slate-700 text-slate-400'
            }`}
          >
            交点表示
          </button>
          <button
            onClick={() => {
              setSources([]);
              setElements([]);
              setSelectedId(null);
            }}
            className="flex items-center gap-1 px-2.5 py-1.5 text-xs rounded-md bg-rose-500/10 hover:bg-rose-500/20 text-rose-400 border border-rose-500/30 transition-colors"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            全消去
          </button>
        </div>
      </header>

      {/* メインエリア */}
      <div className="flex flex-1 overflow-hidden">
        {/* 左サイドバー: ツールパレット */}
        <aside className="w-56 bg-slate-900/90 border-r border-slate-800 p-3 flex flex-col gap-4 overflow-y-auto shrink-0">
          <div>
            <h2 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2 flex items-center gap-1.5">
              <Sun className="w-3.5 h-3.5 text-amber-400" />
              光源を追加
            </h2>
            <div className="grid grid-cols-1 gap-1.5">
              {[
                { type: 'laser', label: '単一レーザー' },
                { type: 'beam', label: '平行光線 (ビーム)' },
                { type: 'point', label: '点光源 (360°)' },
                { type: 'white', label: '白色光 (プリズム分光)' },
              ].map((item) => (
                <button
                  key={item.type}
                  onClick={() => addSource(item.type as LightSourceType)}
                  className="flex items-center justify-between px-3 py-2 text-xs bg-slate-800/70 hover:bg-slate-800 border border-slate-700/80 rounded-lg text-left transition-colors group"
                >
                  <span>{item.label}</span>
                  <Plus className="w-3.5 h-3.5 text-slate-500 group-hover:text-sky-400" />
                </button>
              ))}
            </div>
          </div>

          <div>
            <h2 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2 flex items-center gap-1.5">
              <Disc className="w-3.5 h-3.5 text-sky-400" />
              レンズ・プリズム
            </h2>
            <div className="grid grid-cols-1 gap-1.5">
              {[
                { type: 'convex_lens', label: '凸レンズ' },
                { type: 'concave_lens', label: '凹レンズ' },
                { type: 'semicircle', label: '半円形レンズ' },
                { type: 'prism', label: '三角プリズム' },
                { type: 'block', label: 'ガラスブロック' },
              ].map((item) => (
                <button
                  key={item.type}
                  onClick={() => addElement(item.type as OpticalElementType)}
                  className="flex items-center justify-between px-3 py-2 text-xs bg-slate-800/70 hover:bg-slate-800 border border-slate-700/80 rounded-lg text-left transition-colors group"
                >
                  <span>{item.label}</span>
                  <Plus className="w-3.5 h-3.5 text-slate-500 group-hover:text-sky-400" />
                </button>
              ))}
            </div>
          </div>

          <div>
            <h2 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2 flex items-center gap-1.5">
              <Maximize2 className="w-3.5 h-3.5 text-emerald-400" />
              鏡・遮光板
            </h2>
            <div className="grid grid-cols-1 gap-1.5">
              {[
                { type: 'mirror_flat', label: '平面鏡' },
                { type: 'mirror_concave', label: '凹面鏡' },
                { type: 'mirror_convex', label: '凸面鏡' },
                { type: 'blocker', label: 'スリット遮光板' },
              ].map((item) => (
                <button
                  key={item.type}
                  onClick={() => addElement(item.type as OpticalElementType)}
                  className="flex items-center justify-between px-3 py-2 text-xs bg-slate-800/70 hover:bg-slate-800 border border-slate-700/80 rounded-lg text-left transition-colors group"
                >
                  <span>{item.label}</span>
                  <Plus className="w-3.5 h-3.5 text-slate-500 group-hover:text-sky-400" />
                </button>
              ))}
            </div>
          </div>
        </aside>

        {/* 中央: 光学シミュレーションキャンバス */}
        <main className="flex-1 relative bg-slate-950">
          <canvas
            ref={canvasRef}
            onMouseDown={handleMouseDown}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onMouseLeave={handleMouseUp}
            className="w-full h-full block cursor-crosshair"
          />

          {/* 操作ガイドオーバーレイ */}
          <div className="absolute bottom-3 left-3 flex items-center gap-3 px-3 py-1.5 bg-slate-900/80 backdrop-blur-sm border border-slate-800 rounded-lg text-[11px] text-slate-400 pointer-events-none">
            <span className="flex items-center gap-1">
              <MousePointer2 className="w-3 h-3 text-sky-400" />
              ドラッグで移動 / 青いハンドルで回転
            </span>
          </div>
        </main>

        {/* 右サイドバー: プロパティインスペクター */}
        <aside className="w-64 bg-slate-900/90 border-l border-slate-800 p-4 flex flex-col gap-4 overflow-y-auto shrink-0">
          <div className="flex items-center justify-between border-b border-slate-800 pb-2">
            <h2 className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-1.5">
              <Sliders className="w-3.5 h-3.5 text-sky-400" />
              プロパティ調整
            </h2>
            {selectedId && (
              <button
                onClick={deleteSelected}
                title="選択中のアイテムを削除"
                className="p-1 text-rose-400 hover:bg-rose-500/20 rounded transition-colors"
              >
                <Trash2 className="w-4 h-4" />
              </button>
            )}
          </div>

          {selectedSource ? (
            <div className="space-y-4 text-xs">
              <div className="p-2 bg-slate-800/50 rounded border border-slate-700/60 text-sky-300 font-medium">
                光源 ({selectedSource.type})
              </div>

              <div>
                <label className="flex justify-between text-slate-400 mb-1">
                  <span>角度</span>
                  <span>{Math.round((selectedSource.angle * 180) / Math.PI)}°</span>
                </label>
                <input
                  type="range"
                  min={-180}
                  max={180}
                  value={Math.round((selectedSource.angle * 180) / Math.PI)}
                  onChange={(e) => {
                    const rad = (Number(e.target.value) * Math.PI) / 180;
                    setSources((prev) => prev.map((s) => (s.id === selectedSource.id ? { ...s, angle: rad } : s)));
                  }}
                  className="w-full accent-sky-500"
                />
              </div>

              {selectedSource.type !== 'white' && (
                <div>
                  <label className="flex justify-between text-slate-400 mb-1">
                    <span>波長 (色)</span>
                    <span style={{ color: wavelengthToColor(selectedSource.wavelength) }}>
                      {selectedSource.wavelength} nm
                    </span>
                  </label>
                  <input
                    type="range"
                    min={400}
                    max={700}
                    value={selectedSource.wavelength}
                    onChange={(e) => {
                      const wl = Number(e.target.value);
                      setSources((prev) => prev.map((s) => (s.id === selectedSource.id ? { ...s, wavelength: wl } : s)));
                    }}
                    className="w-full accent-sky-500"
                  />
                </div>
              )}

              {selectedSource.type !== 'laser' && (
                <div>
                  <label className="flex justify-between text-slate-400 mb-1">
                    <span>光線本数</span>
                    <span>{selectedSource.rayCount} 本</span>
                  </label>
                  <input
                    type="range"
                    min={3}
                    max={40}
                    value={selectedSource.rayCount}
                    onChange={(e) => {
                      const count = Number(e.target.value);
                      setSources((prev) => prev.map((s) => (s.id === selectedSource.id ? { ...s, rayCount: count } : s)));
                    }}
                    className="w-full accent-sky-500"
                  />
                </div>
              )}

              {selectedSource.type === 'beam' && (
                <div>
                  <label className="flex justify-between text-slate-400 mb-1">
                    <span>ビーム幅</span>
                    <span>{selectedSource.spread} px</span>
                  </label>
                  <input
                    type="range"
                    min={20}
                    max={300}
                    value={selectedSource.spread}
                    onChange={(e) => {
                      const spread = Number(e.target.value);
                      setSources((prev) => prev.map((s) => (s.id === selectedSource.id ? { ...s, spread } : s)));
                    }}
                    className="w-full accent-sky-500"
                  />
                </div>
              )}
            </div>
          ) : selectedElement ? (
            <div className="space-y-4 text-xs">
              <div className="p-2 bg-slate-800/50 rounded border border-slate-700/60 text-sky-300 font-medium">
                光学素子 ({selectedElement.type})
              </div>

              <div>
                <label className="flex justify-between text-slate-400 mb-1">
                  <span>回転角度</span>
                  <span>{Math.round((selectedElement.angle * 180) / Math.PI)}°</span>
                </label>
                <input
                  type="range"
                  min={-180}
                  max={180}
                  value={Math.round((selectedElement.angle * 180) / Math.PI)}
                  onChange={(e) => {
                    const rad = (Number(e.target.value) * Math.PI) / 180;
                    setElements((prev) => prev.map((el) => (el.id === selectedElement.id ? { ...el, angle: rad } : el)));
                  }}
                  className="w-full accent-sky-500"
                />
              </div>

              {!selectedElement.type.startsWith('mirror') && selectedElement.type !== 'blocker' && (
                <>
                  <div>
                    <label className="flex justify-between text-slate-400 mb-1">
                      <span>屈折率 (n)</span>
                      <span>{selectedElement.ior.toFixed(2)}</span>
                    </label>
                    <input
                      type="range"
                      min={1.0}
                      max={2.5}
                      step={0.01}
                      value={selectedElement.ior}
                      onChange={(e) => {
                        const ior = Number(e.target.value);
                        setElements((prev) => prev.map((el) => (el.id === selectedElement.id ? { ...el, ior } : el)));
                      }}
                      className="w-full accent-sky-500"
                    />
                    <div className="flex justify-between text-[10px] text-slate-500 mt-0.5">
                      <span>水: 1.33</span>
                      <span>ガラス: 1.52</span>
                      <span>ダイヤ: 2.42</span>
                    </div>
                  </div>

                  <div>
                    <label className="flex justify-between text-slate-400 mb-1">
                      <span>分散の強さ</span>
                      <span>{selectedElement.dispersion.toFixed(3)}</span>
                    </label>
                    <input
                      type="range"
                      min={0}
                      max={0.03}
                      step={0.001}
                      value={selectedElement.dispersion}
                      onChange={(e) => {
                        const dispersion = Number(e.target.value);
                        setElements((prev) =>
                          prev.map((el) => (el.id === selectedElement.id ? { ...el, dispersion } : el))
                        );
                      }}
                      className="w-full accent-sky-500"
                    />
                  </div>
                </>
              )}

              {(selectedElement.type.includes('lens') || selectedElement.type.includes('mirror_con')) && (
                <div>
                  <label className="flex justify-between text-slate-400 mb-1">
                    <span>曲率半径 (R)</span>
                    <span>{selectedElement.curvature} px</span>
                  </label>
                  <input
                    type="range"
                    min={110}
                    max={500}
                    value={selectedElement.curvature}
                    onChange={(e) => {
                      const curvature = Number(e.target.value);
                      setElements((prev) =>
                        prev.map((el) => (el.id === selectedElement.id ? { ...el, curvature } : el))
                      );
                    }}
                    className="w-full accent-sky-500"
                  />
                </div>
              )}

              {selectedElement.type === 'blocker' && (
                <div>
                  <label className="flex justify-between text-slate-400 mb-1">
                    <span>スリット幅</span>
                    <span>{selectedElement.slitWidth || 0} px</span>
                  </label>
                  <input
                    type="range"
                    min={0}
                    max={120}
                    value={selectedElement.slitWidth || 0}
                    onChange={(e) => {
                      const slitWidth = Number(e.target.value);
                      setElements((prev) =>
                        prev.map((el) => (el.id === selectedElement.id ? { ...el, slitWidth } : el))
                      );
                    }}
                    className="w-full accent-sky-500"
                  />
                </div>
              )}

              <div>
                <label className="flex justify-between text-slate-400 mb-1">
                  <span>サイズ (高さ/幅)</span>
                  <span>{selectedElement.height} px</span>
                </label>
                <input
                  type="range"
                  min={60}
                  max={320}
                  value={selectedElement.height}
                  onChange={(e) => {
                    const val = Number(e.target.value);
                    setElements((prev) =>
                      prev.map((el) =>
                        el.id === selectedElement.id
                          ? { ...el, height: val, width: el.type === 'prism' ? val : el.width }
                          : el
                      )
                    );
                  }}
                  className="w-full accent-sky-500"
                />
              </div>
            </div>
          ) : (
            <div className="text-xs text-slate-500 py-8 text-center">
              キャンバス上の光源または光学素子をクリックして選択すると、パラメータを調整できます。
            </div>
          )}

          {/* シミュレーション全体設定 */}
          <div className="mt-auto pt-4 border-t border-slate-800 space-y-3 text-xs">
            <div>
              <label className="flex justify-between text-slate-400 mb-1">
                <span>最大反射・屈折回数</span>
                <span>{maxBounces} 回</span>
              </label>
              <input
                type="range"
                min={1}
                max={30}
                value={maxBounces}
                onChange={(e) => setMaxBounces(Number(e.target.value))}
                className="w-full accent-sky-500"
              />
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}
