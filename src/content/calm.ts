// Calm surfaces painted over X (shadow root, so X's CSS can't reach them):
//  • Finite Feed "You're caught up" pause card (clearfeed:finite-pause from focus.ts)
//  • Clean Thread Reader: a quiet "Read thread" pill on status pages that opens
//    a distraction-free sheet with only the author's posts.

import { loadSettings, SETTINGS_KEY, type Settings, sanitize } from "../shared/settings";
import { isHome } from "./declutter";
import { focalPostId, handleOf, postIdOf, SEL } from "./dom";
import { type FinitePause, getFinitePause } from "./focus";
import { CF_FONT, cfVars, pageIsDark, syncPageTheme } from "./theme";

const SERIF = '"New York","Iowan Old Style",Charter,"Source Serif Pro",Georgia,Cambria,serif';

const CSS = `
:host{all:initial}
*{box-sizing:border-box}
.scrim{position:fixed;inset:0;z-index:2147483645;display:flex;align-items:center;justify-content:center;padding:16px;
  background:var(--cf-scrim);backdrop-filter:blur(10px) saturate(.9);-webkit-backdrop-filter:blur(10px) saturate(.9);
  font:14px/1.45 ${CF_FONT};color:var(--cf-fg);animation:cf-fade .28s ease both}
@keyframes cf-fade{from{opacity:0}}
@keyframes cf-rise{from{opacity:0;transform:translateY(10px) scale(.985)}}
.pause{width:min(380px,100%);padding:28px 24px 20px;border-radius:22px;text-align:center;
  background:var(--cf-glass);backdrop-filter:blur(24px);-webkit-backdrop-filter:blur(24px);
  box-shadow:var(--cf-shadow);animation:cf-rise .36s cubic-bezier(.2,.8,.2,1) both}
.orb{width:56px;height:56px;margin:0 auto 14px;border-radius:50%;display:grid;place-items:center;
  background:radial-gradient(circle at 35% 30%,var(--cf-accent-soft),transparent 70%),var(--cf-accent-soft);
  box-shadow:0 0 0 1px var(--cf-accent-line),0 0 40px var(--cf-accent-soft)}
.orb svg{width:26px;height:26px;color:var(--cf-accent)}
.kicker{color:var(--cf-accent);font-size:11px;font-weight:700;letter-spacing:.12em;text-transform:uppercase}
h2{margin:6px 0 6px;font-size:22px;font-weight:700;letter-spacing:-.02em}
.lede{margin:0 auto;max-width:290px;color:var(--cf-muted);font-size:14px}
.count{display:flex;justify-content:center;gap:22px;margin:18px 0 20px;padding:12px 0;
  border-top:1px solid var(--cf-line);border-bottom:1px solid var(--cf-line)}
.count div{display:flex;flex-direction:column;gap:2px}
.count b{font:700 22px/1.1 ui-monospace,"SF Mono",Menlo,monospace;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.count span{color:var(--cf-muted);font-size:11px;letter-spacing:.04em;text-transform:uppercase}
.actions{display:flex;flex-direction:column;gap:8px}
button{all:unset;box-sizing:border-box;display:flex;align-items:center;justify-content:center;gap:8px;min-height:44px;
  padding:0 16px;border-radius:13px;cursor:pointer;font:650 14.5px/1 ${CF_FONT};transition:filter .15s,background .15s}
button:focus-visible{outline:2px solid var(--cf-accent);outline-offset:2px}
.primary{background:var(--cf-accent);color:var(--cf-accent-ink)}
.primary:hover{filter:brightness(1.07)}
.ghost{color:var(--cf-fg);background:var(--cf-hover);box-shadow:inset 0 0 0 1px var(--cf-line)}
.ghost:hover{background:var(--cf-line)}
.fine{margin-top:12px;color:var(--cf-faint);font-size:11px;letter-spacing:.06em;text-transform:uppercase}

.read-pill{position:fixed;left:50%;translate:-50% 0;bottom:24px;z-index:2147483640;min-height:40px;padding:0 16px 0 12px;
  border-radius:999px;background:var(--cf-glass);color:var(--cf-fg);font:650 13.5px/1 ${CF_FONT};
  backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);box-shadow:var(--cf-shadow);animation:cf-rise .3s ease both}
.read-pill svg{width:16px;height:16px;color:var(--cf-accent)}
.read-pill .n{color:var(--cf-muted);font-weight:550;font-variant-numeric:tabular-nums}
.read-pill:hover{filter:brightness(1.06)}
@media (max-width:700px){.read-pill{bottom:calc(env(safe-area-inset-bottom) + 74px)}}

.reader-scrim{align-items:stretch;padding:0}
.sheet{position:relative;width:min(720px,100%);margin:3vh auto;max-height:94vh;overflow:auto;border-radius:20px;
  background:var(--cf-bg);box-shadow:var(--cf-shadow);animation:cf-rise .34s cubic-bezier(.2,.8,.2,1) both;
  overscroll-behavior:contain;scrollbar-width:thin}
.bar{position:sticky;top:0;z-index:1;display:flex;align-items:center;gap:10px;padding:14px 16px 12px 24px;
  background:linear-gradient(var(--cf-bg) 75%,transparent)}
.who{flex:1;min-width:0}
.who .name{font-weight:700;font-size:15px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.who .meta{color:var(--cf-muted);font-size:12.5px;font-variant-numeric:tabular-nums}
.close{width:36px;min-height:36px;padding:0;border-radius:50%;color:var(--cf-muted);font-size:20px;background:var(--cf-hover)}
.close:hover{color:var(--cf-fg)}
article{padding:8px 56px 56px;font:19px/1.7 ${SERIF};color:var(--cf-fg);letter-spacing:.003em}
article p{margin:0 0 1.05em;white-space:pre-wrap;overflow-wrap:anywhere}
.part{display:flex;align-items:center;gap:10px;margin:1.5em 0 1em;color:var(--cf-faint);
  font:650 11px/1 ${CF_FONT};letter-spacing:.1em;font-variant-numeric:tabular-nums}
.part::before,.part::after{content:"";flex:1;height:1px;background:var(--cf-line)}
.end{margin-top:2em;text-align:center;color:var(--cf-faint);font:12px ${CF_FONT};letter-spacing:.06em;text-transform:uppercase}
@media (max-width:600px){.sheet{margin:0;max-height:100vh;height:100%;border-radius:0}
  article{padding:4px 22px 48px;font-size:18px}.bar{padding:12px 12px 10px 22px}}
`;

const ICON_PAUSE = ["M20 12.8A8 8 0 1 1 11.2 4a6.2 6.2 0 0 0 8.8 8.8Z"];
const ICON_BOOK = [
	"M4 5.5A1.5 1.5 0 0 1 5.5 4H11v15H5.5A1.5 1.5 0 0 1 4 17.5Z",
	"M20 5.5A1.5 1.5 0 0 0 18.5 4H13v15h5.5a1.5 1.5 0 0 0 1.5-1.5Z",
];

/** Stroke icon built with DOM APIs (no HTML strings: X enforces Trusted Types). */
function icon(paths: string[]): SVGSVGElement {
	const NS = "http://www.w3.org/2000/svg";
	const svg = document.createElementNS(NS, "svg");
	for (const [k, v] of Object.entries({
		viewBox: "0 0 24 24",
		fill: "none",
		stroke: "currentColor",
		"stroke-width": "1.85",
		"stroke-linecap": "round",
		"stroke-linejoin": "round",
		"aria-hidden": "true",
	}))
		svg.setAttribute(k, v);
	for (const d of paths) {
		const path = document.createElementNS(NS, "path");
		path.setAttribute("d", d);
		svg.append(path);
	}
	return svg;
}

let host: HTMLElement | null = null;
let root: ShadowRoot | null = null;
let settings: Settings | null = null;

function shadow(): ShadowRoot {
	if (root && host?.isConnected) return root;
	host = document.createElement("cf-calm");
	root = host.attachShadow({ mode: "open" });
	const style = document.createElement("style");
	style.textContent = CSS;
	root.append(style);
	document.documentElement.append(host);
	return root;
}

function themed(el: HTMLElement): HTMLElement {
	el.dataset.cfThemed = "1";
	el.setAttribute("style", cfVars(pageIsDark()));
	return el;
}

/** Follow X's theme switches (Default / Dim / Lights out) on open surfaces. */
let lastDark: boolean | null = null;
function retheme(): void {
	const dark = pageIsDark();
	if (dark === lastDark) return;
	lastDark = dark;
	for (const el of root?.querySelectorAll<HTMLElement>("[data-cf-themed]") ?? [])
		el.setAttribute("style", cfVars(dark));
}

function h<K extends keyof HTMLElementTagNameMap>(
	tag: K,
	cls = "",
	text = "",
): HTMLElementTagNameMap[K] {
	const n = document.createElement(tag);
	if (cls) n.className = cls;
	if (text) n.textContent = text;
	return n;
}

// Capture-phase listener keeps X's shortcuts (j/k/l) out and Escape working even after clicking text.
function bindOverlayKeys(onEscape: () => void): () => void {
	const handler = (e: KeyboardEvent) => {
		if (e.key === "Escape") {
			e.preventDefault();
			onEscape();
		}
		e.stopPropagation();
	};
	document.addEventListener("keydown", handler, true);
	return () => document.removeEventListener("keydown", handler, true);
}

// ── Finite Feed pause ─────────────────────────────────────────────────────

let shownPause: FinitePause | null = null;
let unbindPauseKeys: (() => void) | null = null;

const onFeed = () => isHome() || /^\/i\/lists\/\d+\/?$/.test(location.pathname);

function hidePause(): void {
	unbindPauseKeys?.();
	unbindPauseKeys = null;
	root?.querySelector(".pause-scrim")?.remove();
	shownPause = null;
}

export function showFinitePause(p: FinitePause): void {
	if (shownPause === p && root?.querySelector(".pause-scrim")) return;
	hidePause();
	shownPause = p;
	const r = shadow();
	const scrim = themed(h("div", "scrim pause-scrim"));
	const card = h("div", "pause");
	card.setAttribute("role", "dialog");
	card.setAttribute("aria-modal", "true");
	card.setAttribute("aria-labelledby", "cf-pause-title");
	const orb = h("div", "orb");
	orb.append(icon(ICON_PAUSE));
	const title = h("h2", "", "You’re caught up");
	title.id = "cf-pause-title";
	const lede = h(
		"p",
		"lede",
		"That’s the feed you planned for. Anything else can wait — it’ll still be here.",
	);
	const count = h("div", "count");
	for (const [n, label] of [
		[p.seen, "posts read"],
		[p.limit, "your limit"],
	] as const) {
		const d = h("div");
		d.append(h("b", "", String(n)), h("span", "", label));
		count.append(d);
	}
	const actions = h("div", "actions");
	const done = h("button", "primary", "Done for now");
	done.type = "button";
	const more = h("button", "ghost", "Load 15 more");
	more.type = "button";
	more.addEventListener("click", () => {
		p.unlock();
		hidePause();
	});
	done.addEventListener("click", () => {
		// Browsers only let scripts close tabs they opened; otherwise settle into a rest state.
		window.close();
		title.textContent = "Nice. See you later.";
		lede.textContent = "You can close this tab whenever you’re ready.";
		count.remove();
		done.remove();
		more.textContent = "Keep reading (15 more)";
	});
	actions.append(done, more);
	const fine = h("div", "fine", "Finite Feed · Clearfeed");
	card.append(orb, h("div", "kicker", "Finite Feed"), title, lede, count, actions, fine);
	scrim.append(card);
	unbindPauseKeys = bindOverlayKeys(() => {}); // a pause is intentional: no Escape-to-skip
	r.append(scrim);
	done.focus();
}

// ── Clean Thread Reader ───────────────────────────────────────────────────

interface ThreadPost {
	id: string | null;
	text: string;
	name: string;
	time: string | null;
}

/** The author's own consecutive posts around the focal post, as currently mounted. */
function extractThread(): { handle: string; posts: ThreadPost[] } | null {
	const focal = focalPostId();
	const op = location.pathname.match(/^\/(\w{1,20})\/status\//)?.[1]?.toLowerCase();
	if (!focal || !op) return null;
	const articles = [...document.querySelectorAll<HTMLElement>(SEL.tweet)];
	const by = (a: HTMLElement) => (a.dataset.sfxHandle ?? handleOf(a) ?? "").toLowerCase();
	const i = articles.findIndex((a) => postIdOf(a) === focal);
	if (i < 0 || by(articles[i]!) !== op) return null;
	let start = i;
	while (start > 0 && by(articles[start - 1]!) === op) start--;
	let end = i;
	while (end < articles.length - 1 && by(articles[end + 1]!) === op) end++;
	const posts = articles.slice(start, end + 1).map((a) => {
		const textEl = a.querySelector<HTMLElement>(SEL.tweetText);
		const nameEl = a.querySelector<HTMLElement>(SEL.userName);
		return {
			id: postIdOf(a),
			text: (textEl?.textContent || "").trim(),
			name: (nameEl?.querySelector("span")?.textContent ?? "").trim(),
			time: a.querySelector("time")?.getAttribute("datetime") ?? null,
		};
	});
	const seen = new Set<string>();
	const unique = posts.filter((p) => {
		if (!p.text || (p.id && seen.has(p.id))) return false;
		if (p.id) seen.add(p.id);
		return true;
	});
	return { handle: op, posts: unique };
}

let unbindReaderKeys: (() => void) | null = null;

function closeReader(): void {
	unbindReaderKeys?.();
	unbindReaderKeys = null;
	root?.querySelector(".reader-scrim")?.remove();
	document.documentElement.style.removeProperty("overflow");
}

export function openReader(): void {
	const thread = extractThread();
	if (!thread?.posts.length) return;
	closeReader();
	const r = shadow();
	const scrim = themed(h("div", "scrim reader-scrim"));
	const sheet = h("div", "sheet");
	sheet.setAttribute("role", "dialog");
	sheet.setAttribute("aria-modal", "true");
	sheet.setAttribute("aria-label", "Thread reader");
	const bar = h("div", "bar");
	const who = h("div", "who");
	const words = thread.posts.reduce((n, p) => n + p.text.split(/\s+/).length, 0);
	const mins = Math.max(1, Math.round(words / 230));
	const when = thread.posts[0]?.time
		? new Date(thread.posts[0].time).toLocaleDateString(undefined, {
				month: "short",
				day: "numeric",
				year: "numeric",
			})
		: "";
	who.append(
		h("div", "name", thread.posts[0]?.name || `@${thread.handle}`),
		h(
			"div",
			"meta",
			[
				`@${thread.handle}`,
				`${thread.posts.length} ${thread.posts.length === 1 ? "post" : "posts"}`,
				`${mins} min read`,
				when,
			]
				.filter(Boolean)
				.join(" · "),
		),
	);
	const close = h("button", "close", "×");
	close.type = "button";
	close.setAttribute("aria-label", "Close reader");
	close.addEventListener("click", closeReader);
	bar.append(who, close);
	const body = h("article");
	thread.posts.forEach((p, idx) => {
		if (thread.posts.length > 1)
			body.append(h("div", "part", `${idx + 1} / ${thread.posts.length}`));
		for (const para of p.text.split(/\n{2,}/)) body.append(h("p", "", para));
	});
	body.append(h("div", "end", "End of thread · Clearfeed reader"));
	sheet.append(bar, body);
	scrim.append(sheet);
	scrim.addEventListener("click", (e) => {
		if (e.target === scrim) closeReader();
	});
	unbindReaderKeys = bindOverlayKeys(closeReader);
	r.append(scrim);
	document.documentElement.style.overflow = "hidden";
	close.focus();
}

function renderReadPill(): void {
	const n =
		settings?.enabled && settings.threadReaderEnabled && focalPostId()
			? (extractThread()?.posts.length ?? 0)
			: 0;
	const existing = root?.querySelector<HTMLElement>(".read-pill");
	if (n < 2) {
		existing?.remove();
		return;
	}
	if (existing) {
		const count = existing.querySelector(".n");
		if (count && count.textContent !== String(n)) count.textContent = String(n);
		return;
	}
	const pill = themed(h("button", "read-pill"));
	(pill as HTMLButtonElement).type = "button";
	pill.setAttribute("aria-label", "Read thread in Clean Reader");
	pill.append(icon(ICON_BOOK));
	pill.append(h("span", "", "Read thread"), h("span", "n", String(n)));
	pill.addEventListener("click", openReader);
	shadow().append(pill);
}

// ── Boot ──────────────────────────────────────────────────────────────────

let started = false;

export function initCalmUI(): void {
	if (started) return;
	started = true;
	window.addEventListener("clearfeed:finite-pause", (e) => {
		const detail = (e as CustomEvent<FinitePause>).detail;
		if (detail && onFeed()) showFinitePause(detail);
	});
	void loadSettings().then((s) => {
		settings = s;
		renderReadPill();
	});
	try {
		chrome.storage.onChanged.addListener((changes, area) => {
			if (area !== "local" || !changes[SETTINGS_KEY]) return;
			settings = sanitize(changes[SETTINGS_KEY].newValue);
			if (!settings.enabled) {
				hidePause();
				closeReader();
			}
			renderReadPill();
		});
	} catch {
		/* invalidated extension context */
	}
	// SPA navigation + X theme changes: cheap poll, no observers on X's tree.
	setInterval(() => {
		syncPageTheme();
		retheme();
		const p = getFinitePause();
		if (!p || !onFeed() || !settings?.enabled) {
			if (shownPause && (!p || !onFeed())) hidePause();
		} else if (shownPause !== p) showFinitePause(p);
		renderReadPill();
	}, 800);
}
