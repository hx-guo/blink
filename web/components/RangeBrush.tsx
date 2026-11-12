"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Sup from "./Sup";
import { useViewScale } from "@/lib/useWidth";
import { isPanPress, useAnimated, useSpaceHeld, useWheel, ZoomBar } from "./Zoom";

const W = 960;
const PLOT_H = 112;
const HOUR = 3600000;
const DAY = 24 * HOUR;
/** 放大后时间柱的宽度候选，取第一个使柱数不超过 bins 的 */
const UNITS = [HOUR, 2 * HOUR, 3 * HOUR, 6 * HOUR, 12 * HOUR, DAY, 2 * DAY, 5 * DAY, 10 * DAY, 20 * DAY];
/** 最小视窗：时间 3 小时，对数量 0.02 个数量级 */
const MIN_SPAN = { time: 3 * HOUR, log: 0.02 };

/** 视窗用全范围的比例 [a, b] 记，与数据无关；宽度取对数插值 */
type Frac = [number, number];
const lerpFrac = (a: Frac, b: Frac, t: number): Frac => {
  const w = Math.exp(Math.log(a[1] - a[0]) + (Math.log(b[1] - b[0]) - Math.log(a[1] - a[0])) * t);
  const c = (a[0] + a[1]) / 2 + ((b[0] + b[1]) / 2 - (a[0] + a[1]) / 2) * t;
  return [c - w / 2, c + w / 2];
};
const clampFrac = (a: number, w: number): Frac => {
  w = Math.min(1, w);
  a = Math.min(1 - w, Math.max(0, a));
  return [a, a + w];
};

const pad = (n: number) => String(n).padStart(2, "0");
const ymd = (d: Date) => `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}`;

/**
 * 时间刻度：从粗到细试 5、2、1 年，6、3、1 月，10、5、1 天，12、6、3、1 小时，取不超过 `max` 个的最细一档。
 * 标签：年写 2023，月写 2023-04，日写 2023-05-14，小时写 06:00（跨日处写日期）。
 */
function timeTicks(lo: number, hi: number, max: number): { u: number; label: string }[] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) return [];
  const gens: (() => { u: number; label: string }[])[] = [];
  for (const n of [5, 2, 1])
    gens.push(() => {
      const out = [];
      for (let y = Math.ceil(new Date(lo).getUTCFullYear() / n) * n; Date.UTC(y, 0, 1) <= hi; y += n) if (Date.UTC(y, 0, 1) >= lo) out.push({ u: Date.UTC(y, 0, 1), label: String(y) });
      return out;
    });
  for (const n of [6, 3, 1])
    gens.push(() => {
      const out = [];
      const d = new Date(lo);
      for (let m = d.getUTCFullYear() * 12 + d.getUTCMonth(); ; m++) {
        const u = Date.UTC(Math.floor(m / 12), m % 12, 1);
        if (u > hi) break;
        if (u >= lo && (m % 12) % n === 0) out.push({ u, label: m % 12 === 0 ? String(Math.floor(m / 12)) : `${Math.floor(m / 12)}-${pad((m % 12) + 1)}` });
      }
      return out;
    });
  for (const n of [10, 5, 1])
    gens.push(() => {
      const out = [];
      for (let u = Math.ceil(lo / DAY) * DAY; u <= hi; u += DAY) {
        const day = new Date(u).getUTCDate();
        if (n === 1 || ((day - 1) % n === 0 && day + n <= 32)) out.push({ u, label: ymd(new Date(u)) });
      }
      return out;
    });
  for (const n of [12, 6, 3, 1])
    gens.push(() => {
      const out = [];
      for (let u = Math.ceil(lo / (n * HOUR)) * n * HOUR; u <= hi; u += n * HOUR) {
        const d = new Date(u);
        out.push({ u, label: d.getUTCHours() === 0 ? ymd(d) : `${pad(d.getUTCHours())}:00` });
      }
      return out;
    });
  let best = gens[0]();
  for (const g of gens) {
    const t = g();
    if (t.length > max) break;
    best = t;
  }
  return best;
}

/**
 * 对数轴（log10 单位）：先试 1、2、5 倍，再试 1、3 倍，再试 1 倍，再按 1、2、5、10… 个数量级一跳，取第一个
 * 不超过 `max` 个的。放大到不足一个数量级时，在原值上取 1、2、5 × 10ⁿ 的整齐间隔。
 */
function logTicks(lo: number, hi: number, max: number): number[] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) return [];
  const within = (u: number) => u >= lo - 1e-9 && u <= hi + 1e-9;
  if (hi - lo < 1) {
    const a = 10 ** lo, b = 10 ** hi;
    for (const e of [Math.floor(Math.log10(b - a)) - 1, Math.floor(Math.log10(b - a))])
      for (const m of [1, 2, 5]) {
        const step = m * 10 ** e;
        const out: number[] = [];
        for (let v = Math.ceil(a / step) * step; v <= b * (1 + 1e-9); v += step) out.push(Math.log10(v));
        if (out.length <= max && out.length >= 2) return out;
      }
  }
  for (const mantissas of [[1, 2, 5], [1, 3], [1]]) {
    const out: number[] = [];
    for (let e = Math.floor(lo); e <= Math.ceil(hi); e++) for (const m of mantissas) if (within(e + Math.log10(m))) out.push(e + Math.log10(m));
    if (out.length <= max) return out;
  }
  for (const step of [2, 5, 10, 20, 25, 50, 100]) {
    const out: number[] = [];
    for (let e = Math.ceil(lo / step) * step; e <= hi; e += step) out.push(e);
    if (out.length <= max) return out;
  }
  return [Math.ceil(lo), Math.floor(hi)];
}

/**
 * 范围选择：事件按所选量的直方图，按住拖动选一段，点一下选中那一根柱子。时间按 UTC 日取整，
 * 放大到柱宽不足一天时按柱宽取整；对数量（时长、虚警率）在 log10 上分箱与选取。可放大：按钮、
 * Ctrl/⌘ + 滚轮或捏合；“move” 时拖动平移。`selection` 用原始单位（毫秒或原值）。
 */
export default function RangeBrush({
  kind,
  values,
  selection,
  onChange,
  tick,
  bins = 96,
  focus = 0,
}: {
  kind: "time" | "log";
  values: number[];
  selection: [number, number] | null;
  /** 不给时只看不选：左键拖动也是平移 */
  onChange?: (s: [number, number] | null) => void;
  /** 刻度标签，参数为原始单位（时间轴自己写刻度，此函数只用于对数量） */
  tick: (v: number) => string;
  bins?: number;
  /** 每变一次，视窗缓动到当前所选（快速选取用） */
  focus?: number;
}) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [svgEl, setSvgEl] = useState<SVGSVGElement | null>(null);
  const setSvg = useCallback((n: SVGSVGElement | null) => {
    svgRef.current = n;
    setSvgEl(n);
  }, []);
  const [scaleRef, k] = useViewScale<HTMLDivElement>(W);
  const H = PLOT_H + 28 * k;
  const [drag, setDrag] = useState<{ from: number; to: number; x0: number } | null>(null);
  const [pan, setPan] = useState<{ x0: number; view: Frac } | null>(null);
  const anim = useAnimated<Frac>([0, 1], lerpFrac);
  const space = useSpaceHeld(svgEl);
  const t = (v: number) => (kind === "log" ? Math.log10(v) : v);
  const inv = (u: number) => (kind === "log" ? 10 ** u : u);

  const { ts, lo, hi } = useMemo(() => {
    const ts = values.map((v) => (kind === "log" ? Math.log10(v) : v)).filter(Number.isFinite);
    let lo = Math.min(...ts), hi = Math.max(...ts);
    if (kind === "time") {
      lo = Date.UTC(new Date(lo).getUTCFullYear(), new Date(lo).getUTCMonth(), 1);
      hi = Date.UTC(new Date(hi).getUTCFullYear(), new Date(hi).getUTCMonth() + 1, 1);
    } else {
      lo = Math.floor(lo * 4) / 4;
      hi = Math.ceil(hi * 4) / 4;
    }
    return { ts, lo, hi };
  }, [values, kind]);
  // 画面上的视窗（动画中）与动画终点；柱按终点分，过渡时柱宽不跳
  const vlo = lo + anim.shown[0] * (hi - lo), vhi = lo + anim.shown[1] * (hi - lo);
  const tlo = lo + anim.target[0] * (hi - lo), thi = lo + anim.target[1] * (hi - lo);
  const zoomed = anim.target[1] - anim.target[0] < 1 - 1e-9;

  // 柱的边界：全图等分 bins 段；放大的时间轴用整齐的柱宽（小时、天），对齐 UTC
  const { edges, unit } = useMemo(() => {
    const unit = kind === "time" && zoomed ? UNITS.find((u) => (thi - tlo) / u <= bins) : undefined;
    const edges: number[] = [];
    if (unit) for (let u = Math.floor(tlo / unit) * unit; u < thi + unit; u += unit) edges.push(u);
    else for (let j = 0; j <= bins; j++) edges.push(tlo + (j * (thi - tlo)) / bins);
    return { edges, unit };
  }, [kind, zoomed, tlo, thi, bins]);
  const counts = useMemo(() => {
    const n = edges.length - 1, a = edges[0], w = (edges[n] - a) / n;
    const c = new Array(n).fill(0);
    for (const u of ts) if (u >= a && u <= edges[n]) c[Math.min(n - 1, Math.floor((u - a) / w))]++;
    return c;
  }, [ts, edges]);

  const minW = MIN_SPAN[kind] / (hi - lo);
  const setWindow = (a: number, b: number) => {
    const w = Math.max(minW, (b - a) / (hi - lo));
    anim.to(clampFrac(((a + b) / 2 - lo) / (hi - lo) - w / 2, w));
  };
  /** 以值 u 为不动点缩放，不动点取当前画面里的位置。按钮缓动（宽度在终点上累积）；滚轮、捏合直接到位 */
  const zoomAt = (factor: number, u?: number, instant = false) => {
    const [a0, b0] = anim.current();
    const f = u == null ? (a0 + b0) / 2 : (u - lo) / (hi - lo);
    const r = (f - a0) / (b0 - a0);
    const at = (w: number) => clampFrac(f - r * w, w);
    const w1 = Math.min(1, Math.max(minW, ((instant ? b0 - a0 : anim.target[1] - anim.target[0])) / factor));
    if (instant) return anim.jump(at(w1));
    anim.to(at(w1), (a, b, t) => at(Math.exp(Math.log(a[1] - a[0]) + (Math.log(b[1] - b[0]) - Math.log(a[1] - a[0])) * t)));
  };
  const uAt = (clientX: number) => {
    const r = svgRef.current!.getBoundingClientRect();
    return vlo + Math.min(1, Math.max(0, (clientX - r.left) / r.width)) * (vhi - vlo);
  };
  useWheel(svgEl, {
    zoom: (f, cx) => zoomAt(f, uAt(cx), true),
    // 放大后横向滑动（触控板双指左右滑、Shift + 滚轮）平移；竖向滚动照常滚页面
    canPan: (dx, dy) => anim.current()[1] - anim.current()[0] < 1 - 1e-9 && Math.abs(dx) > Math.abs(dy),
    pan: (dx) => {
      const [a, b] = anim.current();
      anim.jump(clampFrac(a + (dx / svgRef.current!.getBoundingClientRect().width) * (b - a), b - a));
    },
  });

  // 外部要求时（focus 变了）放大到所选，两边各留 15%
  useEffect(() => {
    if (!focus || !selection) return;
    const a = t(selection[0]), b = t(selection[1]);
    setWindow(a - (b - a) * 0.15, b + (b - a) * 0.15);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focus]);

  // 目录还没读进来（没有值）时什么都不画
  if (!ts.length) return null;
  const xMax = Math.max(3, Math.floor(W / k / (kind === "time" ? 95 : 75)));
  const ticks: { u: number; label: string }[] =
    kind === "time" ? timeTicks(vlo, vhi, xMax) : logTicks(vlo, vhi, xMax).map((u) => ({ u, label: tick(inv(u)) }));
  const x = (u: number) => ((u - vlo) / (vhi - vlo)) * W;
  /** 时间选取取整到天；柱宽不足一天时取整到柱宽 */
  const grain = unit && unit < DAY ? unit : DAY;
  const snap = (a: number, b: number): [number, number] => {
    const [u0, u1] = a < b ? [a, b] : [b, a];
    if (kind === "time") return [Math.floor(u0 / grain) * grain, Math.max(Math.floor(u0 / grain) * grain + grain, Math.ceil(u1 / grain) * grain)];
    return [u0, u1];
  };
  const maxCount = Math.max(1, ...counts);
  const label = (u: number) => (kind === "time" ? (u % DAY ? `${ymd(new Date(u))} ${pad(new Date(u).getUTCHours())}:00` : ymd(new Date(u))) : tick(inv(u)));

  const shown: [number, number] | null = drag ? snap(drag.from, drag.to) : selection ? [t(selection[0]), t(selection[1])] : null;
  const inSel = (j: number) => !shown || (edges[j + 1] > shown[0] && edges[j] < shown[1]);
  const fit = shown && !drag ? () => setWindow(shown[0] - (shown[1] - shown[0]) * 0.15, shown[1] + (shown[1] - shown[0]) * 0.15) : undefined;

  return (
    <div className="flex flex-col gap-2">
      <ZoomBar zoomed={zoomed} selectable={!!onChange} onZoom={(f) => zoomAt(f)} onFit={selection ? fit : undefined} onReset={() => anim.to([0, 1])} />
      <div ref={scaleRef}>
        <svg
          ref={setSvg}
          viewBox={`0 0 ${W} ${H}`}
          className="w-full h-auto select-none"
          style={{ touchAction: "none", cursor: pan ? "grabbing" : space || !onChange ? "grab" : "crosshair" }}
          role={onChange ? "slider" : "img"}
          aria-label={
            onChange
              ? "Drag to select a range, right-click to clear; Ctrl or ⌘ and scroll to zoom; drag with the middle button, or with Space held, to pan"
              : "Ctrl or ⌘ and scroll to zoom; drag to pan"
          }
          onContextMenu={(e) => {
            // 右键取消选取
            e.preventDefault();
            if (selection) onChange?.(null);
          }}
          onPointerDown={(e) => {
            (e.target as Element).setPointerCapture?.(e.pointerId);
            if (isPanPress(e, space) || (!onChange && e.button === 0)) {
              e.preventDefault();
              return setPan({ x0: e.clientX, view: anim.current() });
            }
            if (e.button !== 0) return;
            const u = uAt(e.clientX);
            setDrag({ from: u, to: u, x0: e.clientX });
          }}
          onPointerMove={(e) => {
            if (pan) {
              const r = svgRef.current!.getBoundingClientRect();
              const [a, b] = pan.view;
              anim.jump(clampFrac(a - ((e.clientX - pan.x0) / r.width) * (b - a), b - a));
            } else if (drag) setDrag({ ...drag, to: uAt(e.clientX) });
          }}
          onPointerUp={(e) => {
            if (pan) return setPan(null);
            if (!drag) return;
            if (Math.abs(e.clientX - drag.x0) < 4) {
              // 点一下：选中那根柱子；点空的地方或再点已选的那根，取消选取
              const j = edges.findIndex((v, i) => i < edges.length - 1 && drag.from >= v && drag.from < edges[i + 1]);
              const [a, b] = j >= 0 ? snap(edges[j], edges[j + 1]) : [0, 0];
              const same = selection && Math.abs(t(selection[0]) - a) < 1e-6 && Math.abs(t(selection[1]) - b) < 1e-6;
              onChange?.(j < 0 || !counts[j] || same ? null : [inv(a), inv(b)]);
            } else {
              const [a, b] = snap(drag.from, drag.to);
              onChange?.([inv(a), inv(b)]);
            }
            setDrag(null);
          }}
        >
          {counts.map((c, j) => {
            const h = c ? Math.max(1.5, (c / maxCount) * (PLOT_H - 6)) : 0;
            const x0 = x(edges[j]), x1 = x(edges[j + 1]);
            return (
              <rect
                key={j}
                x={x0}
                y={PLOT_H - h}
                width={Math.max(0, x1 - x0)}
                shapeRendering="crispEdges"
                height={h}
                fill={shown && inSel(j) ? "var(--accent)" : "var(--ink)"}
                opacity={shown ? (inSel(j) ? 0.85 : 0.18) : 0.42}
              >
                <title>{`${c} TGFs, ${label(edges[j])} – ${label(edges[j + 1])}`}</title>
              </rect>
            );
          })}
          <line x1={0} x2={W} y1={PLOT_H + 0.5} y2={PLOT_H + 0.5} stroke="var(--border-strong)" strokeWidth={0.75} />
          {ticks.map(({ u, label }) => (
            <g key={u}>
              <line x1={x(u)} x2={x(u)} y1={PLOT_H} y2={PLOT_H + 4 * k} stroke="var(--border-strong)" strokeWidth={0.75 * k} />
              {/* 落在两端的标签向里对齐，不伸出图外 */}
              <text x={x(u)} y={PLOT_H + 19 * k} textAnchor={x(u) < 40 * k ? "start" : x(u) > W - 40 * k ? "end" : "middle"} fontSize={13 * k} fill="var(--text-secondary)" className="tabular">
                <Sup text={label} svg />
              </text>
            </g>
          ))}
          {shown && (
            <g pointerEvents="none">
              <rect x={x(shown[0])} y={0} width={Math.max(1, x(shown[1]) - x(shown[0]))} height={PLOT_H} fill="var(--accent-soft)" />
              <line x1={x(shown[0])} x2={x(shown[0])} y1={0} y2={PLOT_H} stroke="var(--accent)" strokeWidth={0.75} />
              <line x1={x(shown[1])} x2={x(shown[1])} y1={0} y2={PLOT_H} stroke="var(--accent)" strokeWidth={0.75} />
            </g>
          )}
        </svg>
      </div>
    </div>
  );
}
