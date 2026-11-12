"use client";

import { useEffect, useRef, useState } from "react";

/**
 * 平滑过渡的视图：`to` 从当前画面缓动（三次缓出，约 0.2 s）到目标，`jump` 直接到位（拖动平移用）。
 * `target` 是动画的终点，滚轮连续缩放时在它上面累积。`lerp` 可按次给，缩放时用它保持光标下的点不动。
 */
export function useAnimated<T>(initial: T, lerp: (a: T, b: T, t: number) => T, ms = 220) {
  const [shown, setShown] = useState(initial);
  const [target, setTarget] = useState(initial);
  const now = useRef(initial);
  const raf = useRef(0);
  useEffect(() => () => cancelAnimationFrame(raf.current), []);
  const show = (v: T) => {
    now.current = v;
    setShown(v);
  };
  const jump = (v: T) => {
    cancelAnimationFrame(raf.current);
    setTarget(v);
    show(v);
  };
  const to = (v: T, f: (a: T, b: T, t: number) => T = lerp) => {
    cancelAnimationFrame(raf.current);
    setTarget(v);
    // 起点取第一帧的时间戳：rAF 的时间戳是这一帧开始的时刻，可能早于这里的 performance.now()
    // （前面有长任务时早很多），用它算会得到负的进度，缓动外推出极大的视窗
    const from = now.current;
    let t0 = -1;
    const step = (t1: number) => {
      if (t0 < 0) t0 = t1;
      const t = Math.min(1, Math.max(0, (t1 - t0) / ms));
      show(t < 1 ? f(from, v, 1 - (1 - t) ** 3) : v);
      if (t < 1) raf.current = requestAnimationFrame(step);
    };
    raf.current = requestAnimationFrame(step);
  };
  /** 当前画面（事件处理里读，不在渲染里读） */
  const current = () => now.current;
  return { shown, target, to, jump, current };
}

/**
 * 滚轮和触控板：
 * - Ctrl/⌘ + 滚轮（触控板双指捏合也是这个事件）缩放，`zoom` 的倍数大于 1 为放大。捏合的 deltaY 很小，
 *   按 e^(−d/100) 与手指张合一致；鼠标滚轮一格（约 100）截到 50，即每格约 1.6 倍。
 * - 不按键的滚动（触控板双指滑动、Shift + 滚轮）交给 `pan`，但只在 `canPan` 说可以时（例如已经放大）
 *   才拦下，否则照常滚动页面。
 * 跟手：不做缓动，一帧内的事件合并成一次、在下一帧直接画到位。React 的 onWheel 是被动监听，拦不住
 * 页面缩放和滚动，所以直接挂原生监听。
 */
export function useWheel(
  el: Element | null,
  handlers: {
    zoom: (factor: number, clientX: number, clientY: number) => void;
    pan?: (dx: number, dy: number) => void;
    canPan?: (dx: number, dy: number) => boolean;
  },
) {
  const cb = useRef(handlers);
  useEffect(() => {
    cb.current = handlers;
  });
  useEffect(() => {
    if (!el) return;
    let f = 1, x = 0, y = 0, dx = 0, dy = 0, raf = 0;
    const flush = () => {
      raf = 0;
      const g = f, px = dx, py = dy;
      f = 1;
      dx = dy = 0;
      if (g !== 1) cb.current.zoom(g, x, y);
      if (px || py) cb.current.pan?.(px, py);
    };
    const h = (e: Event) => {
      const w = e as WheelEvent;
      const m = w.deltaMode === 1 ? 16 : w.deltaMode === 2 ? 400 : 1;
      if (w.ctrlKey || w.metaKey) {
        f *= Math.exp(-Math.max(-50, Math.min(50, w.deltaY * m)) / 100);
        x = w.clientX;
        y = w.clientY;
      } else {
        const { pan, canPan } = cb.current;
        if (!pan || !(canPan?.(w.deltaX * m, w.deltaY * m) ?? true)) return;
        dx += w.deltaX * m;
        dy += w.deltaY * m;
      }
      w.preventDefault();
      if (!raf) raf = requestAnimationFrame(flush);
    };
    el.addEventListener("wheel", h, { passive: false });
    return () => {
      el.removeEventListener("wheel", h);
      cancelAnimationFrame(raf);
    };
  }, [el]);
}

/**
 * 指针在 el 上时按住空格：拖动改为平移（同设计软件）。此时空格不再滚动页面；输入框里的空格不管。
 */
export function useSpaceHeld(el: Element | null) {
  const [held, setHeld] = useState(false);
  useEffect(() => {
    if (!el) return;
    let over = false;
    const enter = () => (over = true);
    const leave = () => (over = false);
    const typing = (t: EventTarget | null) => t instanceof HTMLElement && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName));
    const down = (e: KeyboardEvent) => {
      if (e.code !== "Space" || typing(e.target) || !over) return;
      e.preventDefault();
      setHeld(true);
    };
    const up = (e: KeyboardEvent) => e.code === "Space" && setHeld(false);
    const blur = () => setHeld(false);
    el.addEventListener("pointerenter", enter);
    el.addEventListener("pointerleave", leave);
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", blur);
    return () => {
      el.removeEventListener("pointerenter", enter);
      el.removeEventListener("pointerleave", leave);
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", blur);
    };
  }, [el]);
  return held;
}

/**
 * 鼠标按键的分工同即时战略游戏：左键选取，中键（或按住空格时的左键）平移，右键取消选取。
 * 触控板没有中键，用双指滑动或空格平移。
 */
export const isPanPress = (e: { button: number }, space: boolean) => e.button === 1 || (space && e.button === 0);

/**
 * 图上方的一行：放大到所选、全图、缩小、放大。按钮总在原位，用不了时变灰，不随状态出现或消失，
 * 连点时不会点错。
 */
export function ZoomBar({
  zoomed,
  onZoom,
  onFit,
  onReset,
  selectable = true,
}: {
  zoomed: boolean;
  /** 图不能选取时（只看的图）不放“放大到所选” */
  selectable?: boolean;
  onZoom: (factor: number) => void;
  /** 有选择时才给 */
  onFit?: () => void;
  onReset: () => void;
}) {
  const btn = (label: string, on: boolean, act: () => void, aria?: string) => (
    <button
      className="link-btn"
      aria-label={aria}
      disabled={!on}
      style={on ? undefined : { color: "var(--text-muted)", opacity: 0.45, cursor: "default", textDecoration: "none" }}
      onClick={act}
    >
      {label}
    </button>
  );
  return (
    <div className="caption flex items-baseline justify-end gap-3 flex-wrap">
      {selectable && btn("zoom to selection", !!onFit, () => onFit?.())}
      {btn("full view", zoomed, onReset)}
      {btn("−", zoomed, () => onZoom(1 / 2), "Zoom out")}
      {btn("+", true, () => onZoom(2), "Zoom in")}
    </div>
  );
}
