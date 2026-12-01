// One-tap action menu (opened from any flag/badge) and an undo toast.
// Rendered in a shadow root so X's CSS can't leak in or out.

import type { Place } from "../core/country";
import { isModelSignal, type ModelCategory, type Verdict } from "../core/score";
import { CF_FONT, categoryOf, cfVars } from "./theme";

export interface MenuModel {
	handle: string;
	place: Place | null;
	masked: boolean;
	verdict: Verdict | null;
	modelCategory?: ModelCategory;
	mutedBy: string | null;
	isMuted: boolean;
	isBlocked: boolean;
	isTrusted: boolean;
	isCountryHidden: boolean;
	isCountryWatched: boolean;
	vote: "fine" | "spam" | null;
	syncWithX: boolean;
	selectedText: string;
}

export type MenuAction =
	| { type: "mute" | "block" | "trust"; on: boolean }
	| { type: "hideCountry" | "watchCountry"; on: boolean }
	| { type: "muteWord"; word: string }
	| { type: "syncWithX"; on: boolean }
	| { type: "vote"; vote: "fine" | "spam" | null }
	| { type: "manage" };

const CSS = `
:host{all:initial}
.scrim{position:fixed;inset:0;z-index:2147483646}
.menu{position:fixed;z-index:2147483647;width:min(312px,calc(100vw - 24px));max-height:min(72vh,540px);overflow:auto;
  box-sizing:border-box;padding:6px;border-radius:16px;background:var(--cf-surface);color:var(--cf-fg);
  box-shadow:var(--cf-shadow);font:14px/1.4 ${CF_FONT};-webkit-font-smoothing:antialiased;
  animation:cf-pop .16s cubic-bezier(.2,.8,.2,1) both;scrollbar-width:thin}
@keyframes cf-pop{from{opacity:0;transform:translateY(-4px) scale(.98)}}
.head{display:flex;align-items:flex-start;gap:10px;padding:10px 10px 6px}
.head-copy{flex:1;min-width:0}
.title{font-weight:700;letter-spacing:-.01em;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.sub{color:var(--cf-muted);font-size:12px;margin-top:2px}
.cat{flex:0 0 auto;display:inline-flex;align-items:center;height:22px;padding:0 9px;border-radius:999px;
  font-size:11.5px;font-weight:650;font-variant-numeric:tabular-nums;background:var(--cf-hover);color:var(--cf-muted)}
.cat[data-tone=amber]{background:var(--cf-amber-soft);color:var(--cf-amber)}
.cat[data-tone=teal]{background:var(--cf-accent-soft);color:var(--cf-accent)}
.cat[data-tone=coral]{background:var(--cf-coral-soft);color:var(--cf-coral)}
.why{margin:4px 6px 8px;padding:8px 10px;list-style:none;font-size:12px;color:var(--cf-muted);
  border-radius:10px;background:var(--cf-inset);box-shadow:inset 0 0 0 1px var(--cf-line)}
.why-k{margin:0 0 4px;color:var(--cf-faint);font-size:10px;font-weight:700;letter-spacing:.1em;text-transform:uppercase}
.why li{display:flex;justify-content:space-between;gap:8px;padding:2px 0}
.why b{font-weight:600;color:var(--cf-fg);font-variant-numeric:tabular-nums;font-family:ui-monospace,"SF Mono",Menlo,monospace;font-size:11.5px}
.sep{height:1px;background:var(--cf-line);margin:4px 4px}
button.item{all:unset;box-sizing:border-box;display:flex;align-items:center;gap:10px;width:100%;min-height:42px;
  padding:8px 10px;border-radius:10px;cursor:pointer}
button.item:hover,button.item:focus-visible{background:var(--cf-hover)}
button.item:focus-visible{box-shadow:inset 0 0 0 1.5px var(--cf-accent-line)}
.ico{width:20px;text-align:center}
.on{margin-left:auto;color:var(--cf-accent);font-weight:700}
.votes{display:flex;gap:6px;padding:2px 4px 6px}
.votes button{all:unset;box-sizing:border-box;flex:1;text-align:center;min-height:40px;padding:10px 6px;border-radius:11px;
  background:var(--cf-inset);box-shadow:inset 0 0 0 1px var(--cf-line);cursor:pointer;font-weight:600;font-size:13px}
.votes button:hover,.votes button:focus-visible{background:var(--cf-hover);box-shadow:inset 0 0 0 1px var(--cf-line-strong)}
.votes button[aria-pressed=true]{box-shadow:inset 0 0 0 1px var(--cf-accent-line);color:var(--cf-accent);background:var(--cf-accent-soft)}
.word{display:flex;gap:6px;padding:6px 6px}
.word input{flex:1;min-width:0;padding:8px 10px;border-radius:10px;border:1px solid var(--cf-line-strong);background:var(--cf-inset);color:inherit;font:inherit;font-size:13px}
.word input:focus{outline:2px solid var(--cf-accent-line);outline-offset:0}
.word button{all:unset;padding:8px 14px;border-radius:10px;background:var(--cf-accent);color:var(--cf-accent-ink);font-weight:650;font-size:13px;cursor:pointer}
.mirror{display:flex;align-items:center;justify-content:space-between;padding:8px 10px 6px;font-size:12px;color:var(--cf-muted)}
.switch{all:unset;width:36px;height:22px;border-radius:11px;background:var(--cf-line-strong);position:relative;cursor:pointer;transition:background .18s}
.switch[aria-checked=true]{background:var(--cf-accent)}
.switch::after{content:"";position:absolute;top:3px;left:3px;width:16px;height:16px;border-radius:50%;background:#fff;box-shadow:0 1px 2px rgba(0,0,0,.3);transition:transform .18s}
.switch[aria-checked=true]::after{transform:translateX(14px)}
.toast{position:fixed;left:50%;bottom:calc(24px + env(safe-area-inset-bottom));transform:translateX(-50%);z-index:2147483647;display:flex;gap:12px;align-items:center;
  padding:10px 10px 10px 14px;border-radius:14px;background:var(--cf-glass);color:var(--cf-fg);font:600 14px/1.2 ${CF_FONT};
  backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);box-shadow:var(--cf-shadow);max-width:calc(100vw - 32px);
  animation:cf-toast .22s cubic-bezier(.2,.8,.2,1) both}
@keyframes cf-toast{from{opacity:0;transform:translate(-50%,8px)}}
.toast::before{content:"";flex:0 0 auto;width:7px;height:7px;border-radius:50%;background:var(--cf-accent);box-shadow:0 0 10px var(--cf-accent)}
.toast button{all:unset;cursor:pointer;padding:6px 10px;border-radius:9px;color:var(--cf-accent);background:var(--cf-accent-soft);font-weight:650}
`;

// A bar's 👍/👎 asks the next openMenu call to vote instead of opening (same action + undo toast).
let queuedVote: "fine" | "spam" | null = null;
export function queueVote(vote: "fine" | "spam"): void {
	queuedVote = vote;
}

let host: HTMLElement | null = null;
let root: ShadowRoot | null = null;

function shadow(): ShadowRoot {
	if (root && host?.isConnected) return root;
	host = document.createElement("sfx-overlay");
	root = host.attachShadow({ mode: "open" });
	const style = document.createElement("style");
	style.textContent = CSS;
	root.append(style);
	document.documentElement.append(host);
	return root;
}

export function closeMenu(): void {
	root?.querySelectorAll(".scrim, .menu").forEach((n) => {
		n.remove();
	});
}

export function openMenu(anchor: HTMLElement, m: MenuModel, act: (a: MenuAction) => void): void {
	closeMenu();
	if (queuedVote) {
		const vote = queuedVote;
		queuedVote = null;
		act({ type: "vote", vote: m.vote === vote ? null : vote });
		return;
	}
	const r = shadow();
	const scrim = document.createElement("div");
	scrim.className = "scrim";
	scrim.addEventListener("click", closeMenu);
	const menu = document.createElement("div");
	menu.className = "menu";
	menu.setAttribute("role", "menu");
	menu.setAttribute("style", cfVars());
	menu.addEventListener("keydown", (e) => {
		if (e.key === "Escape") closeMenu();
		if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
		e.preventDefault();
		const items = [...menu.querySelectorAll<HTMLElement>("button.item")];
		const i = items.indexOf(r.activeElement as HTMLElement);
		const next =
			e.key === "ArrowDown" ? (i + 1) % items.length : (i - 1 + items.length) % items.length;
		items[next]?.focus();
	});

	const head = document.createElement("div");
	head.className = "head";
	const title = document.createElement("div");
	title.className = "title";
	title.textContent = `@${m.handle}`;
	const sub = document.createElement("div");
	sub.className = "sub";
	const parts: string[] = [];
	if (m.place)
		parts.push(`${m.place.emoji} ${m.place.name}${m.masked ? " · may be inaccurate" : ""}`);
	if (m.mutedBy) parts.push(`Muted: “${m.mutedBy}”`);
	else if (m.verdict && m.verdict.label !== "ok")
		parts.push(
			`${m.verdict.label === "trusted" ? "Trusted" : m.verdict.label === "farm" ? "Farm" : "Slop"} · score ${m.verdict.score}`,
		);
	sub.textContent = parts.join(" · ") || "No signals";
	const copy = document.createElement("div");
	copy.className = "head-copy";
	copy.append(title, sub);
	head.append(copy);
	const cat = categoryOf(m.verdict, m.mutedBy ?? (m.isMuted ? "account" : null), m.modelCategory);
	if (cat) {
		const pill = document.createElement("span");
		pill.className = "cat";
		pill.dataset.tone = cat.tone;
		pill.textContent = cat.text;
		head.append(pill);
	}
	menu.append(head);

	const reasons = (m.verdict?.signals ?? [])
		.filter((s) => isModelSignal(s) || s.weight !== 0)
		.slice(0, 5);
	if (reasons.length) {
		const why = document.createElement("ul");
		why.className = "why";
		const k = document.createElement("li");
		k.className = "why-k";
		k.textContent = "Why";
		why.append(k);
		for (const s of reasons) {
			const li = document.createElement("li");
			const t = document.createElement("span");
			t.textContent = s.reason;
			const w = document.createElement("b");
			w.textContent = `${s.weight > 0 ? "+" : ""}${s.weight}`;
			li.append(t);
			if (s.weight !== 0) li.append(w);
			why.append(li);
		}
		menu.append(why);
	}
	const sep = () => {
		const d = document.createElement("div");
		d.className = "sep";
		return d;
	};
	// One-tap verdict feedback: applied immediately, kept for calibration.
	const votes = document.createElement("div");
	votes.className = "votes";
	for (const [vote, label] of [
		["fine", "👍 Looks fine"],
		["spam", "👎 Spam / slop"],
	] as const) {
		const b = document.createElement("button");
		b.type = "button";
		b.textContent = label;
		b.setAttribute("aria-pressed", String(m.vote === vote));
		b.addEventListener("click", () => {
			closeMenu();
			act({ type: "vote", vote: m.vote === vote ? null : vote });
		});
		votes.append(b);
	}
	menu.append(votes, sep());

	const item = (icon: string, label: string, on: boolean, run: () => void) => {
		const b = document.createElement("button");
		b.className = "item";
		b.setAttribute("role", "menuitem");
		const i = document.createElement("span");
		i.className = "ico";
		i.textContent = icon;
		const l = document.createElement("span");
		l.textContent = label;
		b.append(i, l);
		if (on) {
			const c = document.createElement("span");
			c.className = "on";
			c.textContent = "✓";
			b.append(c);
		}
		b.addEventListener("click", () => {
			closeMenu();
			run();
		});
		menu.append(b);
		return b;
	};

	item("🔇", m.isMuted ? `Unmute @${m.handle}` : `Mute @${m.handle}`, m.isMuted, () =>
		act({ type: "mute", on: !m.isMuted }),
	);
	item("⛔", m.isBlocked ? `Unblock @${m.handle}` : `Block @${m.handle}`, m.isBlocked, () =>
		act({ type: "block", on: !m.isBlocked }),
	);
	item("✅", m.isTrusted ? "Stop trusting" : "Always show (trust)", m.isTrusted, () =>
		act({ type: "trust", on: !m.isTrusted }),
	);
	if (m.place) {
		item(
			m.place.emoji,
			m.isCountryHidden ? `Show ${m.place.name}` : `Hide all from ${m.place.name}`,
			m.isCountryHidden,
			() => act({ type: "hideCountry", on: !m.isCountryHidden }),
		);
		item(
			"👀",
			m.isCountryWatched ? `Unwatch ${m.place.name}` : `Watch ${m.place.name} (score stricter)`,
			m.isCountryWatched,
			() => act({ type: "watchCountry", on: !m.isCountryWatched }),
		);
	}

	item("🗂️", "Manage mutes & blocks…", false, () => act({ type: "manage" }));

	const word = document.createElement("form");
	word.className = "word";
	const input = document.createElement("input");
	input.placeholder = "Mute a word or phrase";
	input.value = m.selectedText.slice(0, 60);
	input.setAttribute("aria-label", "Word or phrase to mute");
	const add = document.createElement("button");
	add.type = "submit";
	add.textContent = "Mute";
	word.append(input, add);
	word.addEventListener("submit", (e) => {
		e.preventDefault();
		const w = input.value.trim();
		if (!w) return;
		closeMenu();
		act({ type: "muteWord", word: w });
	});
	menu.append(sep(), word);

	const mirror = document.createElement("div");
	mirror.className = "mirror";
	const ml = document.createElement("span");
	ml.textContent = "Sync mutes & blocks with X";
	const sw = document.createElement("button");
	sw.className = "switch";
	sw.setAttribute("role", "switch");
	sw.setAttribute("aria-checked", String(m.syncWithX));
	sw.setAttribute("aria-label", "Sync mutes and blocks with X");
	sw.addEventListener("click", () => {
		const next = sw.getAttribute("aria-checked") !== "true";
		sw.setAttribute("aria-checked", String(next));
		act({ type: "syncWithX", on: next });
	});
	mirror.append(ml, sw);
	menu.append(mirror);

	r.append(scrim, menu);
	const rect = anchor.getBoundingClientRect();
	const w = menu.offsetWidth;
	const h = menu.offsetHeight;
	const left = Math.min(Math.max(12, rect.left), window.innerWidth - w - 12);
	const below = rect.bottom + 6;
	const top = below + h > window.innerHeight - 12 ? Math.max(12, rect.top - h - 6) : below;
	menu.style.left = `${left}px`;
	menu.style.top = `${top}px`;
	(menu.querySelector("button.item") as HTMLElement | null)?.focus();
}

let toastTimer: ReturnType<typeof setTimeout> | null = null;

export function toast(text: string, undo?: () => void): void {
	const r = shadow();
	r.querySelector(".toast")?.remove();
	if (toastTimer) clearTimeout(toastTimer);
	const t = document.createElement("div");
	t.className = "toast";
	t.setAttribute("style", cfVars());
	t.setAttribute("role", "status");
	const s = document.createElement("span");
	s.textContent = text;
	t.append(s);
	if (undo) {
		const b = document.createElement("button");
		b.textContent = "Undo";
		b.addEventListener("click", () => {
			t.remove();
			undo();
		});
		t.append(b);
	}
	r.append(t);
	toastTimer = setTimeout(() => t.remove(), 5000);
}
