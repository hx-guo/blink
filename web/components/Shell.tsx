"use client";

import Link from "next/link";
import { site } from "@/site.config";
import { BASE, instrumentHref, utc } from "@/lib/format";
import type { Index } from "@/lib/types";
import { useJson } from "@/lib/useData";

/** 多久以前，粗到小时或天 */
export function ago(t: string): string {
  const h = (Date.now() - Date.parse(t)) / 3.6e6;
  if (h < 1) return "within the hour";
  if (h < 1.5) return "an hour ago";
  if (h < 48) return `${Math.round(h)} hours ago`;
  return `${Math.round(h / 24)} days ago`;
}

/** 更新时刻，到分钟，UTC：2026-11-12 08:16 UTC */
export const updatedAt = (t: string) => `${utc(t, 0).slice(0, 16)} UTC`;

/**
 * 读者所在时区的同一时刻：16:16 GMT+8；与 UTC 不在同一天时带上日期。读者就在 UTC 时区时不写。
 */
function localTime(t: string): string | null {
  const d = new Date(t);
  if (d.getTimezoneOffset() === 0) return null;
  const time = d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", timeZoneName: "short" });
  const day = d.toLocaleDateString("en-CA");
  return day === t.slice(0, 10) ? time : `${day} ${time}`;
}

/** 页头：刊名、导航与最近一次更新（index.json，运行时取） */
export function Header() {
  const { data: index } = useJson<Index>("index.json");
  const demo = index?.instruments.some((i) => i.demo);
  const unvalidated = index?.instruments.filter((i) => !i.public) ?? [];
  return (
    <header className="page pt-10">
      <div className="flex items-baseline gap-10 flex-wrap pb-4" style={{ borderBottom: "0.5px solid var(--border-strong)" }}>
        <Link href="/" className="nav" style={{ color: "var(--text-primary)" }}>
          <span style={{ fontSize: 15, letterSpacing: "0.16em", textTransform: "uppercase" }}>TGF Catalog</span>
        </Link>
        <nav className="flex items-baseline gap-6 label">
          <Link href="/" className="nav">Catalog</Link>
          {index?.instruments.map((i) => (
            <Link key={i.slug} href={instrumentHref(i.slug)} className="nav">{i.instrument}</Link>
          ))}
          <Link href="/about/" className="nav">About</Link>
        </nav>
        {index && (
          <span className="ml-auto label" style={{ color: "var(--text-primary)" }}>
            Updated <span className="tabular">{updatedAt(index.generated_at)}</span>
            {localTime(index.generated_at) && <span className="tabular secondary"> ({localTime(index.generated_at)})</span>}
            <span className="muted"> · {ago(index.generated_at)}</span>
          </span>
        )}
      </div>
      {(demo || unvalidated.length > 0) && (
        <div className="caption py-2" style={{ borderBottom: "0.5px solid var(--border)" }}>
          {demo && (
            <div>
              <strong>Demo data.</strong> Events are from the Insight-HXMT/HE catalog v6; their light curves, GRB tests
              and the exposure are simulated for development. Do not use these pages for science.
            </div>
          )}
          {unvalidated.length > 0 && (
            <div>
              <strong>Internal site.</strong> Not yet validated for release: {unvalidated.map((i) => i.instrument).join(", ")}.
            </div>
          )}
        </div>
      )}
    </header>
  );
}

export function Footer() {
  const { data: index } = useJson<Index>("index.json");
  return (
    <footer className="page pb-14">
      <div className="pt-3 flex flex-wrap justify-between gap-4 caption" style={{ borderTop: "0.5px solid var(--border-strong)" }}>
        <span>
          <Link href="/about/">About the catalog</Link>
          <span className="muted"> · </span>
          <a href={`${BASE}/THIRD-PARTY-NOTICES.txt`}>Third-party notices</a>
          {index && <span className="muted"> · pipeline {index.instruments.map((i) => i.blink_git).join(", ")}</span>}
        </span>
        <span className="flex gap-6">
          {site.email && <a href={`mailto:${site.email}`}>{site.email}</a>}
          {site.tel && <span>{site.tel}</span>}
        </span>
      </div>
    </footer>
  );
}

/** 整页的提示（找不到、出错），与页面开头同一版式：标题、一句话、回目录的链接 */
export function Notice({ title, children }: { title: string; children?: React.ReactNode }) {
  return (
    <section className="margin-grid pt-14 pb-10">
      <div />
      <div>
        <h1 style={{ fontSize: "clamp(28px, 3.4vw, 36px)", lineHeight: 1.15, fontWeight: 400 }}>{title}</h1>
        <p className="mt-5 secondary prose" style={{ maxWidth: "34em", fontSize: 17, lineHeight: 1.6 }}>
          {children} Find events in the <Link href="/">catalog</Link>.
        </p>
      </div>
    </section>
  );
}

/** 整页在取数据时：同一位置一行淡字，出错时换成 Notice */
export function PageLoading({ error, what }: { error: string | null; what: string }) {
  if (error) return <Notice title={`Could not load ${what}`}>The server answered: {error}.</Notice>;
  return (
    <section className="margin-grid pt-14">
      <div />
      <p className="muted">Loading {what}…</p>
    </section>
  );
}

export function Loading({ error, what }: { error: string | null; what: string }) {
  return <p className={error ? "" : "muted"}>{error ? `Could not load ${what}: ${error}` : `Loading ${what}…`}</p>;
}
