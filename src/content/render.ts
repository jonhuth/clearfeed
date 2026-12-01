// Everything we paint into X: inline flag/verdict chips, collapsed-post bars,
// the thread fold bar, the high-signal reply accent, and (via calm.ts) the
// Finite Feed pause card and the Clean Thread Reader.

import type { Place } from "../core/country";
import type { ModelCategory, Verdict } from "../core/score";
import { initCalmUI } from "./calm";
import { chipAnchor } from "./dom";
import { queueVote } from "./menu";
import { categoryOf, syncPageTheme } from "./theme";

// Latest tap handler per chip host, so reused articles never act on stale data.
const tapHandlers = new WeakMap<HTMLElement, (anchor: HTMLElement) => void>();

const STYLE_ID = "sfx-styles";

const FONT =
	'TwitterChirp,-apple-system,BlinkMacSystemFont,"SF Pro Text",Inter,system-ui,sans-serif';

// Tones are tuned per X theme via html[data-cf-theme] (set from the page background).
const CSS = `
html{--cf-teal:#2DD4BF;--cf-teal-soft:rgba(45,212,191,.13);--cf-teal-line:rgba(45,212,191,.32);
  --cf-amber:#F59E0B;--cf-amber-soft:rgba(245,158,11,.14);--cf-coral:#FB7185;--cf-coral-soft:rgba(251,113,133,.14);
  --cf-slate:#94A3B8;--cf-slate-soft:rgba(148,163,184,.14);--cf-line:rgba(148,163,184,.16);--cf-bar:rgba(17,27,36,.55)}
html[data-cf-theme="light"]{--cf-teal:#0F766E;--cf-teal-soft:rgba(15,118,110,.09);--cf-teal-line:rgba(15,118,110,.28);
  --cf-amber:#B45309;--cf-amber-soft:rgba(217,119,6,.1);--cf-coral:#E11D48;--cf-coral-soft:rgba(225,29,72,.08);
  --cf-slate:#475569;--cf-slate-soft:rgba(71,85,105,.09);--cf-line:rgba(15,23,42,.08);--cf-bar:rgba(241,245,249,.7)}
.sfx-chips{display:inline-flex!important;align-items:center;gap:3px;margin-left:4px;flex:0 0 auto!important;
  width:max-content!important;white-space:nowrap;vertical-align:middle;line-height:1}
.sfx-chip{all:unset;box-sizing:border-box;display:inline-flex;align-items:center;justify-content:center;height:18px;
  padding:0 3px;border-radius:999px;font:600 12px/1 ${FONT};cursor:pointer;
  touch-action:manipulation;user-select:none;color:inherit;font-variant-numeric:tabular-nums;transition:filter .15s}
.sfx-chip:hover{filter:brightness(1.12)}
.sfx-chip:focus-visible{outline:2px solid var(--cf-teal);outline-offset:1px}
.sfx-flag{font-size:14px}
.sfx-flag[data-masked="1"]{opacity:.55}
.sfx-flag--text{font-size:10px;padding:0 6px;border:1px solid var(--cf-line);color:var(--cf-slate);max-width:9em;overflow:hidden;text-overflow:ellipsis}
.sfx-flag--loading{width:14px;height:10px;background:var(--cf-slate-soft);animation:sfx-pulse 1.2s ease-in-out infinite}
@keyframes sfx-pulse{50%{opacity:.4}}
.sfx-badge{font-size:10.5px;font-weight:650;padding:0 7px;letter-spacing:.01em;box-shadow:inset 0 0 0 1px var(--cf-line)}
.sfx-badge,.sfx-badge[data-tone="slate"]{background:var(--cf-slate-soft);color:var(--cf-slate)}
.sfx-badge[data-tone="amber"]{background:var(--cf-amber-soft);color:var(--cf-amber);box-shadow:none}
.sfx-badge[data-tone="teal"]{background:var(--cf-teal-soft);color:var(--cf-teal);box-shadow:none}
.sfx-badge[data-tone="coral"]{background:var(--cf-coral-soft);color:var(--cf-coral);box-shadow:none}
.sfx-tag{display:inline-flex;align-items:center;height:16px;padding:0 6px;border-radius:999px;
  font:650 9.5px/1 ${FONT};letter-spacing:.06em;text-transform:uppercase;color:var(--cf-teal);
  background:var(--cf-teal-soft);user-select:none}
article[data-cf-priority="high"]{box-shadow:inset 2px 0 0 var(--cf-teal)}
article[data-sfx-state="hide"]:not([data-sfx-reveal]){display:none!important}
article[data-sfx-state="fold"]:not([data-sfx-leader]){display:none!important}
article[data-sfx-state="fold"][data-sfx-leader]>*:not(.sfx-thread-bar){display:none!important}
.sfx-thread-bar,.sfx-bar{display:none;align-items:center;gap:10px;margin:6px 12px;padding:8px 8px 8px 12px;
  border-radius:12px;border:1px solid var(--cf-line);background:var(--cf-bar);color:var(--cf-slate);
  font:13px/1.3 ${FONT};cursor:default;font-variant-numeric:tabular-nums;box-sizing:border-box;min-width:0}
article[data-sfx-state="fold"][data-sfx-leader]>.sfx-thread-bar{display:flex}
article[data-sfx-state="collapse"]:not([data-sfx-reveal])>*:not(.sfx-bar){display:none!important}
article[data-sfx-state="collapse"]:not([data-sfx-reveal])>.sfx-bar{display:flex}
.sfx-thread-bar>span{flex:1;min-width:0}
.sfx-bar>span.sfx-text{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.sfx-mark{flex:0 0 auto;font-style:normal;width:18px;height:18px;border-radius:6px;display:inline-grid;place-items:center;
  background:var(--cf-teal-soft);color:var(--cf-teal);font:700 11px/1 ${FONT}}
.sfx-pill{flex:0 0 auto;display:inline-flex;align-items:center;height:20px;padding:0 8px;border-radius:999px;
  font:650 11px/1 ${FONT};letter-spacing:.01em;font-variant-numeric:tabular-nums;
  background:var(--cf-slate-soft);color:var(--cf-slate)}
.sfx-pill[data-tone="amber"]{background:var(--cf-amber-soft);color:var(--cf-amber)}
.sfx-pill[data-tone="teal"]{background:var(--cf-teal-soft);color:var(--cf-teal)}
.sfx-pill[data-tone="coral"]{background:var(--cf-coral-soft);color:var(--cf-coral)}
.sfx-vote{flex:0 0 auto;display:inline-grid;place-items:center;width:30px;height:30px;border-radius:9px;
  cursor:pointer;font-size:14px;line-height:1;opacity:.72;transition:opacity .15s,background .15s;user-select:none}
.sfx-vote[hidden],.sfx-pill[hidden]{display:none}
.sfx-vote:hover,.sfx-vote:focus-visible{opacity:1;background:var(--cf-slate-soft);outline:none}
.sfx-thread-bar button,.sfx-bar button{all:unset;flex:0 0 auto;cursor:pointer;padding:6px 12px;border-radius:999px;
  color:var(--cf-teal);background:var(--cf-teal-soft);font:650 12.5px/1 ${FONT};transition:filter .15s}
.sfx-thread-bar button:hover,.sfx-bar button:hover{filter:brightness(1.15)}
.sfx-thread-bar button:focus-visible,.sfx-bar button:focus-visible{outline:2px solid var(--cf-teal);outline-offset:1px}
@media (max-width:500px){.sfx-thread-bar,.sfx-bar{margin:6px 8px}.sfx-vote{width:34px;height:34px}}
`;

export function ensureStyles(): void {
	syncPageTheme();
	if (document.getElementById(STYLE_ID)) return;
	const style = document.createElement("style");
	style.id = STYLE_ID;
	style.textContent = CSS;
	(document.head ?? document.documentElement).appendChild(style);
	initCalmUI();
}

export type ChipKind = "flag" | "badge";

export interface ChipModel {
	handle: string;
	place: Place | null;
	/** About lookup pending. */
	loading: boolean;
	masked: boolean;
	verdict: Verdict | null;
	modelCategory?: ModelCategory;
	muted: string | null;
	showFlag: boolean;
	showBadge: boolean;
}

/** "OP" on a status page when the reply is from the thread author, else "Following". */
function priorityTag(article: HTMLElement, handle: string): string | null {
	if (article.dataset.cfPriority !== "high") return null;
	const op = location.pathname.match(/^\/(\w{1,20})\/status\//)?.[1]?.toLowerCase();
	return op && op === handle.toLowerCase() ? "OP" : "Following";
}

export function renderChips(
	article: HTMLElement,
	model: ChipModel,
	onTap: (anchor: HTMLElement) => void,
): void {
	const cat = model.showBadge ? categoryOf(model.verdict, model.muted, model.modelCategory) : null;
	// The collapsed bar reads this to show the same explainable pill.
	if (cat) {
		article.dataset.cfCat = cat.text;
		article.dataset.cfTone = cat.tone;
		if (cat.scored) article.dataset.cfScored = "1";
		else delete article.dataset.cfScored;
	} else {
		delete article.dataset.cfCat;
		delete article.dataset.cfTone;
		delete article.dataset.cfScored;
	}
	let host = article.querySelector<HTMLElement>(":scope .sfx-chips");
	if (!host) {
		const anchor = chipAnchor(article);
		if (!anchor) return;
		host = document.createElement("span");
		host.className = "sfx-chips";
		anchor.after(host);
	}
	tapHandlers.set(host, onTap);
	const tag = priorityTag(article, model.handle);
	const sig = JSON.stringify([
		model.handle,
		model.place?.name,
		model.loading,
		model.masked,
		cat?.text,
		cat?.tone,
		model.showFlag,
		tag,
	]);
	if (host.dataset.sig === sig) return;
	host.dataset.sig = sig;
	host.replaceChildren();

	const make = (cls: string, text: string, label: string) => {
		const b = document.createElement("button");
		b.type = "button";
		b.className = `sfx-chip ${cls}`;
		b.textContent = text;
		b.title = label;
		b.setAttribute("aria-label", label);
		b.addEventListener("click", (e) => {
			e.preventDefault();
			e.stopPropagation();
			const h = b.closest<HTMLElement>(".sfx-chips");
			if (h) tapHandlers.get(h)?.(b);
		});
		return b;
	};

	if (model.showFlag) {
		if (model.place) {
			const isText = model.place.emoji === "🌐";
			const label = `${model.place.name}${model.masked ? " (location may be inaccurate)" : ""} — options`;
			const flag = make(
				`sfx-flag${isText ? " sfx-flag--text" : ""}`,
				isText ? model.place.name : model.place.emoji,
				label,
			);
			if (model.masked) flag.dataset.masked = "1";
			host.append(flag);
		} else if (model.loading) {
			const s = document.createElement("span");
			s.className = "sfx-chip sfx-flag--loading";
			s.setAttribute("aria-hidden", "true");
			host.append(s);
		}
	}
	const label = model.muted ? "muted" : model.verdict?.label;
	if (cat && (label === "slop" || label === "farm" || label === "muted")) {
		const badge = make("sfx-badge", cat.text, `${cat.text} — why and options`);
		badge.dataset.label = label;
		badge.dataset.tone = cat.tone;
		if (model.modelCategory && !model.muted) badge.dataset.category = model.modelCategory;
		host.append(badge);
	}
	if (tag) {
		const t = document.createElement("span");
		t.className = "sfx-tag";
		t.textContent = tag;
		t.title =
			tag === "OP"
				? "Thread author — pinned as high signal"
				: "You follow them — pinned as high signal";
		host.append(t);
	}
}

export type { Visibility } from "../core/decide";

import type { Visibility } from "../core/decide";

/** 1-tap 👍/👎 from a bar: routes through the badge menu's vote action (with undo toast). */
function voteFromBar(article: HTMLElement, vote: "fine" | "spam", anchor: HTMLElement): void {
	const chips = article.querySelector<HTMLElement>(":scope .sfx-chips");
	const tap = chips && tapHandlers.get(chips);
	if (!tap) return;
	queueVote(vote);
	tap(anchor);
}

function voteButton(article: HTMLElement, vote: "fine" | "spam"): HTMLElement {
	// Not a <button>: the bar keeps exactly one button (Reveal) for keyboard/test parity.
	const v = document.createElement("span");
	v.className = "sfx-vote";
	v.dataset.vote = vote;
	v.tabIndex = 0;
	v.setAttribute("role", "button");
	// Distinct from the menu's "Looks fine" / "Spam / slop" labels.
	const label = vote === "fine" ? "Good post, not junk" : "Junk, good catch";
	v.setAttribute("aria-label", label);
	v.title = label;
	v.textContent = vote === "fine" ? "👍" : "👎";
	const run = (e: Event) => {
		e.preventDefault();
		e.stopPropagation();
		voteFromBar(article, vote, v);
	};
	v.addEventListener("click", run);
	v.addEventListener("keydown", (e) => {
		if (e.key === "Enter" || e.key === " ") run(e);
	});
	return v;
}

export function applyVisibility(
	article: HTMLElement,
	vis: Visibility,
	summary: string,
	onShow: () => void,
): void {
	if (vis !== "fold") delete article.dataset.sfxLeader;
	// "Show" reveals only the state it was tapped on; any change re-applies.
	if (article.dataset.sfxReveal && article.dataset.sfxReveal !== vis)
		delete article.dataset.sfxReveal;
	if (vis === "show") {
		delete article.dataset.sfxState;
		return;
	}
	article.dataset.sfxState = vis;
	if (vis !== "collapse") return;
	let bar = article.querySelector<HTMLElement>(":scope > .sfx-bar");
	if (!bar) {
		bar = document.createElement("div");
		bar.className = "sfx-bar";
		const pill = document.createElement("span");
		pill.className = "sfx-pill";
		const text = document.createElement("span");
		text.className = "sfx-text";
		const show = document.createElement("button");
		show.type = "button";
		show.textContent = "Reveal";
		show.setAttribute("aria-label", "Show this post");
		show.addEventListener("click", (e) => {
			e.preventDefault();
			e.stopPropagation();
			article.dataset.sfxReveal = article.dataset.sfxState ?? "collapse";
			onShow();
		});
		bar.append(pill, text, voteButton(article, "fine"), voteButton(article, "spam"), show);
		bar.addEventListener("click", (e) => e.stopPropagation());
		article.prepend(bar);
	}
	const cat = article.dataset.cfCat;
	const scored = article.dataset.cfScored === "1";
	const pill = bar.querySelector<HTMLElement>(".sfx-pill")!;
	pill.hidden = !cat;
	if (cat && pill.textContent !== cat) pill.textContent = cat;
	if (pill.dataset.tone !== article.dataset.cfTone)
		pill.dataset.tone = article.dataset.cfTone ?? "slate";
	for (const v of bar.querySelectorAll<HTMLElement>(".sfx-vote")) v.hidden = !scored;
	// The pill already names the category; drop the rule label that leads score summaries.
	const text = scored && cat ? summary.split(" · ").slice(1).join(" · ") || summary : summary;
	const span = bar.querySelector<HTMLElement>(".sfx-text");
	if (span && span.textContent !== text) span.textContent = text;
	if (bar.title !== summary) bar.title = summary;
}

/**
 * One bar for the whole thread: shown on the first folded reply currently in
 * the DOM (X virtualizes the list, so we can't add our own row).
 */
export function renderThreadBar(text: string | null, onShowAll: () => void): void {
	const folded = [...document.querySelectorAll<HTMLElement>('article[data-sfx-state="fold"]')];
	const leader = text ? folded[0] : undefined;
	for (const el of document.querySelectorAll<HTMLElement>("article[data-sfx-leader]"))
		if (el !== leader) delete el.dataset.sfxLeader;
	if (!leader || !text) return;
	leader.dataset.sfxLeader = "1";
	let bar = leader.querySelector<HTMLElement>(":scope > .sfx-thread-bar");
	if (!bar) {
		bar = document.createElement("div");
		bar.className = "sfx-thread-bar";
		// <i>, not <span>: ".sfx-thread-bar span" must stay the summary text.
		const mark = document.createElement("i");
		mark.className = "sfx-mark";
		mark.setAttribute("aria-hidden", "true");
		mark.textContent = "✓";
		const span = document.createElement("span");
		const show = document.createElement("button");
		show.type = "button";
		show.textContent = "Show all";
		bar.append(mark, span, show);
		bar.addEventListener("click", (e) => e.stopPropagation());
		leader.prepend(bar);
	}
	const btn = bar.querySelector("button")!;
	btn.onclick = (e) => {
		e.preventDefault();
		e.stopPropagation();
		onShowAll();
	};
	const span = bar.querySelector<HTMLElement>("span")!;
	if (span.textContent !== text) span.textContent = text;
}

export function clearAll(): void {
	for (const el of document.querySelectorAll(".sfx-chips, .sfx-bar, .sfx-thread-bar")) el.remove();
	for (const el of document.querySelectorAll<HTMLElement>("[data-sfx-state], [data-cf-cat]")) {
		delete el.dataset.sfxState;
		delete el.dataset.sfxReveal;
		delete el.dataset.sfxLeader;
		delete el.dataset.cfCat;
		delete el.dataset.cfTone;
		delete el.dataset.cfScored;
	}
}
