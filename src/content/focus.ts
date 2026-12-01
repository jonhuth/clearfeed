// Runs the declutter toggles on the page: applies classes, keeps labels fresh
// as X re-renders, forces Following, stops autoplay, and the daily nudge.

import { recordReceipt } from "../shared/receipt";
import type { Settings } from "../shared/settings";
import {
	applyDeclutter,
	clickFollowing,
	DECLUTTER_KEY,
	DEFAULT_DECLUTTER,
	type DeclutterState,
	isHome,
	labelAll,
	loadDeclutter,
	sanitizeDeclutter,
} from "./declutter";
import { postIdOf } from "./dom";
import { toast } from "./menu";

let state: DeclutterState | null = null;

let settings: Settings | undefined;
let appliedHome = false;
let seenOnFeed = new Set<string>();
let extra = 0;
let pause: FinitePause | null = null;

export interface FinitePause {
	seen: number;
	limit: number;
	unlock: () => void;
}

export function getFinitePause(): FinitePause | null {
	return pause;
}

export function applyFocusSettings(next: Settings): void {
	if (settings?.defaultHomeTab !== next.defaultHomeTab || settings.enabled !== next.enabled)
		appliedHome = false;
	if (
		settings?.finiteFeedEnabled !== next.finiteFeedEnabled ||
		settings.finiteFeedLimit !== next.finiteFeedLimit ||
		settings.enabled !== next.enabled
	) {
		seenOnFeed = new Set();
		extra = 0;
		pause = null;
	}
	settings = next;
	document.documentElement.classList.toggle(
		"cf-hide-vanity",
		next.enabled && next.hideVanityMetrics,
	);
	if (state) applyDeclutter(next.enabled ? state : DEFAULT_DECLUTTER());
	if (!next.enabled) document.getElementById("sfx-nudge")?.remove();
	scheduleLabel();
}

function applyHome(): void {
	if (!isHome() || settings?.enabled === false) {
		appliedHome = false;
		return;
	}
	if (settings?.enabled && settings.defaultHomeTab === "list" && settings.defaultListUrl) {
		location.replace(settings.defaultListUrl);
	} else if (settings?.enabled && settings.defaultHomeTab === "following") {
		if (!appliedHome) appliedHome = clickFollowing();
	} else if (state?.forceFollowing) {
		if (!appliedHome) appliedHome = clickFollowing();
	}
}

const viewed = new Set<string>();
const inViewport = new WeakSet<HTMLElement>();
let viewport: IntersectionObserver | undefined;

function viewedPost(el: HTMLElement): void {
	if (!settings?.enabled || document.visibilityState === "hidden") return;
	// Never count collapsed, hidden, or folded junk posts as "posts read on purpose".
	const vis = el.dataset.sfxState;
	if (vis === "collapse" || vis === "hide" || vis === "fold") return;
	const id = postIdOf(el);
	if (!id) return;
	if (!viewed.has(id)) {
		viewed.add(id);
		recordReceipt("postsSeen");
	}
	if (
		!settings.finiteFeedEnabled ||
		pause ||
		!(isHome() || /^\/i\/lists\/\d+\/?$/.test(location.pathname)) ||
		seenOnFeed.has(id)
	)
		return;
	seenOnFeed.add(id);
	const limit = settings.finiteFeedLimit + extra;
	if (seenOnFeed.size < limit) return;
	const detail: FinitePause = {
		seen: seenOnFeed.size,
		limit,
		unlock: () => {
			if (pause !== detail) return;
			extra += 15;
			pause = null;
		},
	};
	pause = detail;
	recordReceipt("finitePauses");
	window.dispatchEvent(new CustomEvent("clearfeed:finite-pause", { detail }));
}

export function observeViewedPost(el: HTMLElement): void {
	viewport ??= new IntersectionObserver((entries) => {
		for (const entry of entries) {
			const article = entry.target as HTMLElement;
			if (entry.isIntersecting) {
				inViewport.add(article);
				viewedPost(article);
			} else inViewport.delete(article);
		}
	});
	viewport.observe(el);
	if (inViewport.has(el)) viewedPost(el);
}

// ── Labels: throttled, X re-renders constantly ──────────────────────────
let labelTimer: ReturnType<typeof setTimeout> | null = null;
function scheduleLabel(): void {
	if (labelTimer) return;
	labelTimer = setTimeout(() => {
		labelTimer = null;
		labelAll();
		applyHome();
	}, 300);
}

// ── Autoplay: pause any video that starts without a recent tap on it ─────
let lastTap: { target: EventTarget | null; at: number } = { target: null, at: 0 };
function onPointer(e: Event): void {
	lastTap = { target: e.target, at: Date.now() };
}
function onPlay(e: Event): void {
	if (settings?.enabled === false || !state?.pauseAutoplay) return;
	const video = e.target as HTMLVideoElement;
	if (!(video instanceof HTMLVideoElement)) return;
	const container = video.closest(
		'article, [data-testid="videoComponent"], [data-testid="videoPlayer"]',
	);
	const tapped =
		Date.now() - lastTap.at < 1500 &&
		lastTap.target instanceof Node &&
		(container?.contains(lastTap.target) || video.contains(lastTap.target));
	if (!tapped) video.pause();
}

// ── Daily time nudge ─────────────────────────────────────────────────────
const TIME_KEY = "time_today_v4";
interface TimeToday {
	day: string;
	seconds: number;
	snoozeUntil: number;
}
const today = () => new Date().toLocaleDateString("en-CA");
let tickTimer: ReturnType<typeof setInterval> | null = null;

async function tick(): Promise<void> {
	if (settings?.enabled === false || !state || state.dailyLimitMin <= 0) return;
	if (document.visibilityState !== "visible" || !document.hasFocus()) return;
	let t: TimeToday = { day: today(), seconds: 0, snoozeUntil: 0 };
	try {
		const saved = (await chrome.storage.local.get(TIME_KEY))[TIME_KEY] as TimeToday | undefined;
		if (saved?.day === t.day) t = saved;
		t.seconds += 15;
		await chrome.storage.local.set({ [TIME_KEY]: t });
	} catch {
		return;
	}
	const over = t.seconds >= state.dailyLimitMin * 60;
	if (over && Date.now() > t.snoozeUntil) showNudge(t);
}

function showNudge(t: TimeToday): void {
	if (document.getElementById("sfx-nudge")) return;
	const wrap = document.createElement("div");
	wrap.id = "sfx-nudge";
	wrap.setAttribute("role", "dialog");
	wrap.setAttribute("aria-label", "Time on X today");
	wrap.style.cssText =
		"position:fixed;inset:0;z-index:2147483645;display:flex;align-items:center;justify-content:center;background:rgba(0,0,0,.55);backdrop-filter:blur(6px);-webkit-backdrop-filter:blur(6px);font:15px/1.4 -apple-system,system-ui,sans-serif";
	const card = document.createElement("div");
	card.style.cssText =
		"max-width:340px;margin:16px;padding:22px;border-radius:18px;background:#111B24;color:#F1F5F9;border:1px solid rgba(148,163,184,.18);text-align:center;box-shadow:0 18px 48px rgba(0,0,0,.45)";
	const mins = Math.round(t.seconds / 60);
	// Build via DOM APIs (zero innerHTML: x.com enforces Trusted Types CSP).
	const glyph = document.createElement("div");
	glyph.style.cssText = "font-size:28px";
	glyph.textContent = "⏳";
	const heading = document.createElement("div");
	heading.style.cssText = "font-weight:700;font-size:18px;margin:6px 0";
	heading.textContent = `${mins} minutes on X today`;
	const sub = document.createElement("div");
	sub.style.cssText = "color:#94A3B8;margin-bottom:16px";
	sub.textContent = `You set a ${state?.dailyLimitMin}-minute nudge. Good place to stop?`;
	card.append(glyph, heading, sub);
	const row = document.createElement("div");
	row.style.cssText = "display:flex;gap:8px";
	const btn = (label: string, primary: boolean, run: () => void) => {
		const b = document.createElement("button");
		b.type = "button";
		b.textContent = label;
		b.style.cssText = `flex:1;padding:10px;border-radius:999px;border:0;font:600 14px -apple-system,system-ui,sans-serif;cursor:pointer;${primary ? "background:#2DD4BF;color:#042F2E" : "background:#16222D;color:#F1F5F9;box-shadow:inset 0 0 0 1px rgba(148,163,184,.22)"}`;
		b.addEventListener("click", run);
		row.append(b);
		return b;
	};
	btn("I’m done", true, () => {
		wrap.remove();
		location.href = "about:blank";
	});
	btn("5 more minutes", false, async () => {
		wrap.remove();
		try {
			await chrome.storage.local.set({
				[TIME_KEY]: { ...t, snoozeUntil: Date.now() + 5 * 60_000 },
			});
		} catch {
			/* ignore */
		}
		toast("Snoozed for 5 minutes");
	});
	card.append(row);
	wrap.append(card);
	document.documentElement.append(wrap);
}

// ── Boot ─────────────────────────────────────────────────────────────────
function apply(next: DeclutterState): void {
	state = next;
	applyDeclutter(settings?.enabled === false ? DEFAULT_DECLUTTER() : next);
	scheduleLabel();
	if (next.dailyLimitMin > 0 && !tickTimer) tickTimer = setInterval(() => void tick(), 15_000);
	if (next.dailyLimitMin <= 0 && tickTimer) {
		clearInterval(tickTimer);
		tickTimer = null;
	}
}

export async function initFocus(): Promise<void> {
	apply(await loadDeclutter());
	new MutationObserver(scheduleLabel).observe(document.documentElement, {
		childList: true,
		subtree: true,
	});
	document.addEventListener("pointerdown", onPointer, true);
	document.addEventListener("keydown", onPointer, true);
	document.addEventListener("play", onPlay, true);
	let last = location.href;
	setInterval(() => {
		if (location.href !== last) {
			last = location.href;
			appliedHome = false;
			scheduleLabel();
		}
	}, 500);
	chrome.storage.onChanged.addListener((changes, area) => {
		if (area === "local" && changes[DECLUTTER_KEY])
			apply(sanitizeDeclutter(changes[DECLUTTER_KEY].newValue));
	});
}
