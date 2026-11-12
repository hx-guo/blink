"use client";

import { geoEquirectangular, geoPath } from "d3-geo";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { feature } from "topojson-client";
import type { Topology } from "topojson-specification";
import land110 from "world-atlas/land-110m.json";
import land50 from "world-atlas/land-50m.json";
import { MAP_LAT, type Coverage } from "@/lib/coverage";
import { useMounted } from "@/lib/useMounted";
import { useViewScale } from "@/lib/useWidth";
import Sup from "./Sup";
import { isPanPress, useAnimated, useSpaceHeld, useWheel, ZoomBar } from "./Zoom";

export type MapEvent = {
  key: string;
  lon: number;
  lat: number;
  href: string;
  provisional: boolean;
  /** 电子束：画成方块 */
  beam: boolean;
  rows: [string, string][];
};

const W = 960;
/** 图框外留给刻度标签的边 */
const ML = 44, MB = 26, MT = 1, MR = 1;
/** 纬度范围由轨道倾角定（lib/coverage.ts） */
const LAT_MIN = -MAP_LAT;
const LAT_MAX = MAP_LAT;
const PW = W - ML - MR;
const PH = Math.round((PW / 360) * (LAT_MAX - LAT_MIN));
/** 挂载前占位的高度 */
export const MAP_ASPECT_H = PH + MT + MB;
/** 图框中心；视图以它为准 */
const FX = ML + PW / 2, FY = MT + PH / 2;
const ZMAX = 32;
/** 刻度间隔（度）的候选，从粗到细 */
const STEPS = [60, 30, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05];

/** 经纬度框：[西经界, 东经界, 南纬界, 北纬界]，度 */
export type Region = [number, number, number, number];

/** 放大倍数 z，视图中心 (cx, cy) 为全图坐标；中心夹住，视图不出图框 */
type View = { z: number; cx: number; cy: number };
const FULL: View = { z: 1, cx: FX, cy: FY };
function clampView(z: number, cx: number, cy: number): View {
  z = Math.min(ZMAX, Math.max(1, z));
  const hx = PW / 2 / z, hy = PH / 2 / z;
  return { z, cx: Math.min(ML + PW - hx, Math.max(ML + hx, cx)), cy: Math.min(MT + PH - hy, Math.max(MT + hy, cy)) };
}

/** 放大倍数取对数插值，中心线性插值 */
const lerpView = (a: View, b: View, t: number): View => ({
  z: Math.exp(Math.log(a.z) + (Math.log(b.z) - Math.log(a.z)) * t),
  cx: a.cx + (b.cx - a.cx) * t,
  cy: a.cy + (b.cy - a.cy) * t,
});

const decimals = (step: number) => (step >= 1 ? 0 : step >= 0.1 ? 1 : 2);
const degLabel = (l: number, step: number, pos: string, neg: string) =>
  l === 0 || Math.abs(l) === 180 ? `${Math.abs(l)}°` : `${Math.abs(l).toFixed(decimals(step))}°${l < 0 ? neg : pos}`;
/** 跨 span 度、至少 n 个刻度的最粗间隔 */
const stepFor = (span: number, n: number) => STEPS.find((s) => span / s >= n) ?? STEPS[STEPS.length - 1];
const multiples = (lo: number, hi: number, step: number) => {
  const out: number[] = [];
  for (let i = Math.ceil(lo / step - 1e-9); i * step <= hi + 1e-9; i++) out.push(+(i * step).toFixed(6));
  return out;
};

/**
 * 首页地图，按论文插图的样子：图框、细经纬网、外向刻度，陆地只画轮廓。仪器看得到的区域（轨道倾角
 * 以内、SAA 以外，见 lib/coverage.ts）铺一层深一级的纸色。点悬停出提示，点击进
 * 事件页；`highlight` 非空时选中的点用朱红，其余淡出。可放大：按钮、Ctrl/⌘ + 滚轮或捏合；
 * 左键拖动框选，单击空白处或右键取消；中键或按住空格拖动平移，放大后触控板双指滑动也平移。经纬网和刻度随视图加密。
 */
export default function EventMap({
  events,
  highlight,
  coverage,
  region,
  onRegion,
}: {
  events: MapEvent[];
  highlight: Set<string> | null;
  coverage: Coverage[];
  region: Region | null;
  /** 在空白处拖出一个框来选区域；取消时为 null */
  onRegion: (r: Region | null) => void;
}) {
  const mounted = useMounted();
  const router = useRouter();
  const [scaleRef, k] = useViewScale<HTMLDivElement>(PW + MR);
  const svgRef = useRef<SVGSVGElement | null>(null);
  // 外框 div：接指针和滚轮（坐标轴那层 svg 叠在数据层上面，不接指针，悬停才落到点上）
  const [boxEl, setBoxEl] = useState<HTMLDivElement | null>(null);
  const setBox = useCallback(
    (n: HTMLDivElement | null) => {
      scaleRef(n);
      setBoxEl(n);
    },
    [scaleRef],
  );
  const [hover, setHover] = useState<MapEvent | null>(null);
  const [drag, setDrag] = useState<{ a: [number, number]; b: [number, number] } | null>(null);
  const anim = useAnimated<View>(FULL, lerpView);
  const view = anim.shown;
  const space = useSpaceHeld(boxEl);
  const [panning, setPanning] = useState(false);
  const press = useRef<{ x: number; y: number; id: number; view: View; pan: boolean } | null>(null);
  const suppressClick = useRef(false);
  const projection = useMemo(
    () =>
      geoEquirectangular()
        .scale(PW / (2 * Math.PI))
        .translate([ML + PW / 2, MT + (LAT_MAX / (LAT_MAX - LAT_MIN)) * PH]),
    [],
  );

  // 屏幕坐标（viewBox 单位）↔ 全图坐标 ↔ 经纬度
  const toScreen = ([x, y]: [number, number]): [number, number] => [FX + (x - view.cx) * view.z, FY + (y - view.cy) * view.z];
  const toBase = ([x, y]: [number, number]): [number, number] => [view.cx + (x - FX) / view.z, view.cy + (y - FY) / view.z];
  const xy = (lon: number, lat: number) => (projection([lon, lat]) ?? [0, 0]) as [number, number];
  const lonLat = (s: [number, number]) => projection.invert!(toBase(s))!;
  // 浏览器坐标 → viewBox 坐标；clamp 时夹在图框内
  const toPlot = (cx: number, cy: number, clamp = true): [number, number] => {
    const pt = svgRef.current!.createSVGPoint();
    pt.x = cx;
    pt.y = cy;
    const p = pt.matrixTransform(svgRef.current!.getScreenCTM()!.inverse());
    return clamp ? [Math.min(ML + PW, Math.max(ML, p.x)), Math.min(MT + PH, Math.max(MT, p.y))] : [p.x, p.y];
  };
  /**
   * 以屏幕点 s 为不动点缩放，不动点取当前画面里 s 下的那一点。按钮缓动过去（倍数在动画终点上累积，
   * 连点不丢）；滚轮、捏合 instant，直接到位。
   */
  const zoomAt = (factor: number, s: [number, number] = [FX, FY], instant = false) => {
    const v = anim.current();
    const bx = v.cx + (s[0] - FX) / v.z, by = v.cy + (s[1] - FY) / v.z;
    const at = (z: number) => clampView(z, bx - (s[0] - FX) / z, by - (s[1] - FY) / z);
    const z1 = Math.min(ZMAX, Math.max(1, (instant ? v.z : anim.target.z) * factor));
    if (instant) anim.jump(at(z1));
    else anim.to(at(z1), (a, b, t) => at(Math.exp(Math.log(a.z) + (Math.log(b.z) - Math.log(a.z)) * t)));
  };
  useWheel(boxEl, {
    zoom: (f, cx, cy) => {
      setHover(null);
      zoomAt(f, toPlot(cx, cy), true);
    },
    // 放大后的双指滑动平移（滚动的像素 → 全图单位）；全图时照常滚动页面
    canPan: () => anim.current().z > 1,
    pan: (dx, dy) => {
      setHover(null);
      const v = anim.current(), u = (svgRef.current!.getBoundingClientRect().width / (PW + MR)) * v.z;
      anim.jump(clampView(v.z, v.cx + dx / u, v.cy + dy / u));
    },
  });

  // 画的顺序：选中的在上，同层里电子束在上（只有几个，别被盖住）
  const ordered = useMemo(() => {
    const rank = (e: MapEvent) => (highlight?.has(e.key) ? 2 : 0) + (e.beam ? 1 : 0);
    return [...events].sort((a, b) => rank(a) - rank(b));
  }, [events, highlight]);
  // 点的全图坐标，按画的顺序（选中的在上）
  const pts = useMemo(() => ordered.map((e) => (projection([e.lon, e.lat]) ?? [0, 0]) as [number, number]), [ordered, projection]);
  /**
   * 数据层（覆盖区、经纬网、陆地、点）画在一张 canvas 上，每帧按当前视图整张重画，缩放过程中也是清晰的。
   * 陆地和覆盖区是缓存好的 Path2D，画时只套变换；陆地全图时用 110m 的轮廓（一个像素约 0.4°，看不出
   * 差别），放大到 2.5 倍以上换 50m。
   */
  const shapes = useMemo(() => {
    if (typeof Path2D === "undefined") return null; // 预渲染（服务器端）时没有 canvas
    const path = geoPath(projection).digits(2);
    const land = (t: unknown) => new Path2D(path(feature(t as Topology, (t as Topology).objects.land as never)) ?? "");
    const ring = (pts: [number, number][]) => pts.map(([lo, la]) => (projection([lo, la]) ?? [0, 0]) as [number, number]);
    const cover = coverage.map((c) => {
      const [, yN] = projection([0, c.inclination])!;
      const [, yS] = projection([0, -c.inclination])!;
      const band = new Path2D();
      band.rect(ML, yN, PW, yS - yN);
      const hole = new Path2D(band);
      ring(c.saa).forEach(([x, y], i) => (i ? hole.lineTo(x, y) : hole.moveTo(x, y)));
      hole.closePath();
      return { band, hole };
    });
    return { coarse: land(land110), fine: land(land50), cover };
  }, [projection, coverage]);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [cssSize, setCssSize] = useState<[number, number]>([0, 0]);
  const [canvasEl, setCanvasEl] = useState<HTMLCanvasElement | null>(null);
  const setCanvas = useCallback((n: HTMLCanvasElement | null) => {
    canvasRef.current = n;
    setCanvasEl(n);
  }, []);
  useEffect(() => {
    if (!canvasEl) return;
    const ro = new ResizeObserver(([e]) => setCssSize([e.contentRect.width, e.contentRect.height]));
    ro.observe(canvasEl);
    return () => ro.disconnect();
  }, [canvasEl]);
  // 颜色取自 CSS 变量；深浅色切换时重画
  const [, setTheme] = useState(0);
  useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const bump = () => setTheme((t) => t + 1);
    mq.addEventListener("change", bump);
    const mo = new MutationObserver(bump);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class"] });
    return () => {
      mq.removeEventListener("change", bump);
      mo.disconnect();
    };
  }, []);

  /** 点的直径（CSS 像素）：随放大略变大，z^0.35 */
  const dotD = (e: MapEvent, z: number) => {
    const picked = highlight && highlight.has(e.key);
    return 2 * (hover === e ? 4 : picked ? 2 : 1.45) * Math.sqrt(k) * Math.pow(z, 0.35);
  };
  /** canvas 的 CSS 像素 ↔ 全图坐标 */
  const unit = cssSize[0] / PW;
  const baseToCss = (v: View, [x, y]: [number, number]): [number, number] => [(FX - ML + (x - v.cx) * v.z) * unit, (FY - MT + (y - v.cy) * v.z) * unit];

  useLayoutEffect(() => {
    const cv = canvasRef.current;
    if (!cv || !cssSize[0] || !shapes) return;
    const dpr = window.devicePixelRatio || 1;
    const bw = Math.round(cssSize[0] * dpr), bh = Math.round(cssSize[1] * dpr);
    if (cv.width !== bw || cv.height !== bh) {
      cv.width = bw;
      cv.height = bh;
    }
    const ctx = cv.getContext("2d")!;
    const css = getComputedStyle(cv);
    const col = (n: string) => css.getPropertyValue(n).trim();
    const v = view, u = unit * dpr;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, bw, bh);
    // 全图坐标 → 设备像素
    ctx.setTransform(v.z * u, 0, 0, v.z * u, (FX - ML - v.cx * v.z) * u, (FY - MT - v.cy * v.z) * u);
    const px = 1 / (v.z * unit); // 一个 CSS 像素合多少全图单位

    ctx.fillStyle = col("--exposure");
    for (const c of shapes.cover) {
      ctx.save();
      ctx.clip(c.band);
      ctx.fill(c.hole, "evenodd");
      ctx.restore();
    }

    // 经纬网：与刻度同一套间隔，经线加密一倍
    const [w0, n0] = projection.invert!([v.cx - PW / 2 / v.z, v.cy - PH / 2 / v.z])!;
    const [e0, s0] = projection.invert!([v.cx + PW / 2 / v.z, v.cy + PH / 2 / v.z])!;
    const lonStep = stepFor(e0 - w0, 5.5) / 2, latStep = stepFor(n0 - s0, 4);
    ctx.beginPath();
    for (const l of multiples(w0, e0, lonStep)) {
      if (Math.abs(l) >= 180) continue;
      const [x] = projection([l, 0])!;
      ctx.moveTo(x, MT);
      ctx.lineTo(x, MT + PH);
    }
    for (const l of multiples(s0, n0, latStep)) {
      if (Math.abs(l) >= LAT_MAX) continue;
      const [, y] = projection([0, l])!;
      ctx.moveTo(ML, y);
      ctx.lineTo(ML + PW, y);
    }
    ctx.strokeStyle = col("--axis");
    ctx.globalAlpha = 0.6;
    ctx.lineWidth = (0.35 / k) * px;
    ctx.stroke();

    ctx.strokeStyle = col("--land");
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 0.55 * px;
    ctx.lineJoin = "round";
    ctx.stroke(v.z < 2.5 ? shapes.coarse : shapes.fine);

    // 点：设备像素里逐个画圆（叠在一起处更深，密集区看得出来）；图框外的跳过。暂定事件画成空心。
    // 电子束画成方块，面积略大于圆点
    const mark = (X: number, Y: number, r: number, beam: boolean) => {
      ctx.beginPath();
      if (beam) ctx.rect(X - r * 1.05, Y - r * 1.05, r * 2.1, r * 2.1);
      else ctx.arc(X, Y, r, 0, 2 * Math.PI);
      ctx.fill();
    };
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    const ink = col("--ink"), accent = col("--accent"), surface = col("--surface");
    for (let i = 0; i < ordered.length; i++) {
      const e = ordered[i];
      const [x, y] = baseToCss(v, pts[i]);
      const r = (dotD(e, v.z) / 2) * dpr;
      const X = x * dpr, Y = y * dpr;
      if (X < -r || Y < -r || X > bw + r || Y > bh + r) continue;
      const on = !highlight || highlight.has(e.key);
      const picked = highlight && on;
      ctx.globalAlpha = on ? (picked ? 0.9 : 0.42) : 0.08;
      if (e.beam && on) ctx.globalAlpha = 0.9;
      ctx.fillStyle = picked && !e.provisional ? accent : ink;
      mark(X, Y, e.beam ? r * 1.25 : r, e.beam);
      if (e.provisional) {
        ctx.fillStyle = surface;
        mark(X, Y, Math.max(0.25, (e.beam ? r * 1.25 : r) - 0.8 * dpr), e.beam);
      }
    }
    ctx.globalAlpha = 1;
  });

  /** 悬停：离指针最近、落在点上（外加 3 px）的那个，上面的点优先 */
  const hit = (clientX: number, clientY: number): MapEvent | null => {
    const cv = canvasRef.current;
    if (!cv) return null;
    const r = cv.getBoundingClientRect();
    const mx = clientX - r.left, my = clientY - r.top;
    if (mx < 0 || my < 0 || mx > r.width || my > r.height) return null;
    for (let i = ordered.length - 1; i >= 0; i--) {
      const [x, y] = baseToCss(view, pts[i]);
      const rr = dotD(ordered[i], view.z) / 2 + 3;
      if ((x - mx) ** 2 + (y - my) ** 2 <= rr * rr) return ordered[i];
    }
    return null;
  };

  const H = MT + PH + MB * k;
  if (!mounted) return <div ref={scaleRef} style={{ aspectRatio: `${PW + MR} / ${H}` }} />;

  const z = view.z;
  // 看得见的经纬度范围，及其刻度
  const [w0, n0] = lonLat([ML, MT]);
  const [e0, s0] = lonLat([ML + PW, MT + PH]);
  const lonStep = stepFor(e0 - w0, 5.5);
  const latStep = stepFor(n0 - s0, 4);
  const lonTicks = multiples(w0, e0, lonStep).filter((l) => Math.abs(l) < 180);
  const latTicks = multiples(s0, n0, latStep).filter((l) => Math.abs(l) < LAT_MAX);
  const hoverXY = hover ? toScreen(xy(hover.lon, hover.lat)) : null;
  const boxLeft = hoverXY ? hoverXY[0] < W * 0.62 : true;
  const box = drag ?? (region ? { a: toScreen(xy(region[0], region[3])), b: toScreen(xy(region[1], region[2])) } : null);
  const fit = () => {
    if (!region) return;
    const [x0, y0] = xy(region[0], region[3]);
    const [x1, y1] = xy(region[1], region[2]);
    const zf = 0.85 * Math.min(PW / Math.max(1, x1 - x0), PH / Math.max(1, y1 - y0));
    anim.to(clampView(zf, (x0 + x1) / 2, (y0 + y1) / 2));
  };
  // 放大后框选的精度跟着变细
  const round = (v: number) => +v.toFixed(z < 4 ? 0 : z < 16 ? 1 : 2);

  return (
    <div className="flex flex-col gap-2">
      <ZoomBar zoomed={z > 1} onZoom={(f) => zoomAt(f)} onFit={region ? fit : undefined} onReset={() => anim.to(FULL)} />
      <div style={{ paddingLeft: k > 1.2 ? 40 : 0 }}>
        <div
          ref={setBox}
          className="relative select-none"
          style={{ cursor: panning ? "grabbing" : space ? "grab" : hover ? "pointer" : "crosshair", touchAction: "none" }}
          onContextMenu={(e) => {
            // 右键取消选取
            e.preventDefault();
            if (region) onRegion(null);
          }}
          onPointerDown={(e) => {
            // 记下起点；移动超过几个像素才算框选或平移，否则留给点的单击
            if (e.button === 2) return;
            const pan = isPanPress(e, space);
            // 中键按下时浏览器会进入自动滚动，拦掉
            if (pan) e.preventDefault();
            press.current = { x: e.clientX, y: e.clientY, id: e.pointerId, view, pan };
          }}
          onPointerMove={(e) => {
            const p0 = press.current;
            if (!p0) {
              const h = hit(e.clientX, e.clientY);
              if (h !== hover) setHover(h);
              return;
            }
            if (p0.pan) {
              if (Math.hypot(e.clientX - p0.x, e.clientY - p0.y) < 5 && !suppressClick.current) return;
              if (!suppressClick.current) {
                (e.currentTarget as Element).setPointerCapture(p0.id);
                setHover(null);
                setPanning(true);
                suppressClick.current = true;
              }
              const [ax, ay] = toPlot(p0.x, p0.y, false);
              const [bx, by] = toPlot(e.clientX, e.clientY, false);
              anim.jump(clampView(p0.view.z, p0.view.cx - (bx - ax) / p0.view.z, p0.view.cy - (by - ay) / p0.view.z));
              return;
            }
            if (!drag) {
              if (Math.hypot(e.clientX - p0.x, e.clientY - p0.y) < 5) return;
              (e.currentTarget as Element).setPointerCapture(p0.id);
              setHover(null);
              setDrag({ a: toPlot(p0.x, p0.y), b: toPlot(e.clientX, e.clientY) });
            } else setDrag({ ...drag, b: toPlot(e.clientX, e.clientY) });
          }}
          onPointerLeave={() => !press.current && setHover(null)}
          onClick={(e) => {
            if (suppressClick.current) {
              suppressClick.current = false;
              return;
            }
            if (space) return;
            // 单击点打开事件页，单击空白处取消选取
            const h = hit(e.clientX, e.clientY);
            if (h) router.push(h.href);
            else if (region) onRegion(null);
          }}
          onPointerUp={() => {
            const p0 = press.current;
            press.current = null;
            if (p0?.pan) {
              setPanning(false);
              // 拖完松手时浏览器还会补发一次单击，别让它打开事件页
              if (suppressClick.current) setTimeout(() => (suppressClick.current = false), 0);
              return;
            }
            if (!drag) return;
            const [x0, x1] = [Math.min(drag.a[0], drag.b[0]), Math.max(drag.a[0], drag.b[0])];
            const [y0, y1] = [Math.min(drag.a[1], drag.b[1]), Math.max(drag.a[1], drag.b[1])];
            setDrag(null);
            suppressClick.current = true;
            setTimeout(() => (suppressClick.current = false), 0);
            if (x1 - x0 < 4 || y1 - y0 < 4) return;
            const [w, n] = lonLat([x0, y0]);
            const [e2, s2] = lonLat([x1, y1]);
            onRegion([round(w), round(e2), round(s2), round(n)]);
          }}
        >
          {/* 数据层：图框大小的 canvas，每帧按当前视图重画 */}
          <canvas
            ref={setCanvas}
            className="absolute"
            style={{ left: 0, top: `${(MT / H) * 100}%`, width: `${(PW / (PW + MR)) * 100}%`, height: `${(PH / H) * 100}%` }}
          />
          {/* 坐标轴层：叠在上面，不接指针 */}
          <svg
            ref={svgRef}
            viewBox={`${ML} 0 ${PW + MR} ${H}`}
            className="relative w-full h-auto"
            style={{ overflow: "visible", pointerEvents: "none" }}
            role="img"
            aria-label="Sub-satellite points of the TGFs over the area searched; drag to select a region, Ctrl or ⌘ and scroll to zoom"
          >
            <defs>
              <clipPath id="map-frame">
                <rect x={ML} y={MT} width={PW} height={PH} />
              </clipPath>
            </defs>
            <g clipPath="url(#map-frame)">
              {box && (
                <rect
                  x={Math.min(box.a[0], box.b[0])}
                  y={Math.min(box.a[1], box.b[1])}
                  width={Math.abs(box.b[0] - box.a[0])}
                  height={Math.abs(box.b[1] - box.a[1])}
                  fill="var(--accent-soft)"
                  stroke="var(--accent)"
                  strokeWidth={0.75}
                  pointerEvents="none"
                />
              )}
            </g>
            <rect x={ML} y={MT} width={PW} height={PH} fill="none" stroke="var(--border-strong)" strokeWidth={0.75 * k} />
            {lonTicks.map((l) => {
              const [x] = toScreen(xy(l, 0));
              return (
                <g key={l}>
                  <line x1={x} x2={x} y1={MT + PH} y2={MT + PH + 4 * k} stroke="var(--border-strong)" strokeWidth={0.75 * k} />
                  <text x={x} y={MT + PH + 19 * k} textAnchor="middle" fontSize={13 * k} fill="var(--text-secondary)" className="tabular">{degLabel(l, lonStep, "E", "W")}</text>
                </g>
              );
            })}
            {latTicks.map((l) => {
              const [, y] = toScreen(xy(0, l));
              return (
                <g key={l}>
                  <line x1={ML - 4 * k} x2={ML} y1={y} y2={y} stroke="var(--border-strong)" strokeWidth={0.75 * k} />
                  <text x={ML - 8 * k} y={y} dy="0.35em" textAnchor="end" fontSize={13 * k} fill="var(--text-secondary)" className="tabular">{degLabel(l, latStep, "N", "S")}</text>
                </g>
              );
            })}
          </svg>
          {hover && hoverXY && (
            <div
              className="map-tip"
              style={{
                left: `${((hoverXY[0] - ML + (boxLeft ? 12 : -12)) / (PW + MR)) * 100}%`,
                top: `${(hoverXY[1] / H) * 100}%`,
                transform: `translate(${boxLeft ? "0" : "-100%"}, -50%)`,
              }}
            >
              {hover.rows.map(([k, v], i) => (
                <div key={i}>
                  {k && <span className="muted">{k} </span>}
                  <span className={i === 0 ? "" : "tabular"} style={i === 0 ? { fontWeight: 600 } : undefined}><Sup text={v} /></span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
