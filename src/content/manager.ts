// On-page manager modal for mutes / blocks / countries. Opens from the post
// menu, the popup, or ⌥M. Lives in its own shadow root.

import { LISTS_CSS, mountListsUI } from "../shared/listsUI";
import type { ListName } from "../shared/settings";
import { CF_FONT, cfVars } from "./theme";
import { describeStatus, loadSyncStatus, type SyncStatus } from "./xsync";

const CSS = `
:host{all:initial}
.scrim{position:fixed;inset:0;z-index:2147483646;display:flex;align-items:flex-start;justify-content:center;padding:8vh 12px 12px;box-sizing:border-box;
  background:var(--cf-scrim);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);animation:cf-fade .2s ease both;
  --lm-bg:var(--cf-surface);--lm-fg:var(--cf-fg);--lm-muted:var(--cf-muted);--lm-line:var(--cf-line-strong);--lm-row:var(--cf-inset);--lm-accent:var(--cf-accent)}
@keyframes cf-fade{from{opacity:0}}
@keyframes cf-rise{from{opacity:0;transform:translateY(8px) scale(.985)}}
.modal{width:min(460px,100%);max-height:84vh;display:flex;flex-direction:column;border-radius:20px;background:var(--cf-surface);
  box-shadow:var(--cf-shadow);overflow:hidden;animation:cf-rise .26s cubic-bezier(.2,.8,.2,1) both}
.head{display:flex;align-items:center;gap:10px;padding:16px 14px 10px 18px;font:700 16px/1.2 ${CF_FONT};color:var(--cf-fg);letter-spacing:-.01em}
.mark{width:22px;height:22px;border-radius:7px;display:grid;place-items:center;background:var(--cf-accent-soft);color:var(--cf-accent);
  box-shadow:inset 0 0 0 1px var(--cf-accent-line);font-size:12px}
.title{flex:1}
.kbd{font:600 11px/1 ${CF_FONT};color:var(--cf-muted);padding:4px 7px;border-radius:6px;background:var(--cf-inset);box-shadow:inset 0 0 0 1px var(--cf-line)}
.close{all:unset;cursor:pointer;width:32px;height:32px;border-radius:50%;text-align:center;line-height:32px;font-size:20px;color:var(--cf-muted)}
.close:hover{background:var(--cf-hover);color:var(--cf-fg)}
.close:focus-visible{outline:2px solid var(--cf-accent)}
.body{padding:4px 18px 16px;overflow:auto;--lm-max:52vh}
.hint{color:var(--cf-muted);font:12px ${CF_FONT};padding:10px 18px 14px;border-top:1px solid var(--cf-line);background:var(--cf-inset)}
${LISTS_CSS}
.lm-tab[aria-selected=true]{color:var(--cf-accent-ink)}
.lm-btn{color:var(--cf-accent-ink);border-radius:10px}
.lm-tab .n{font-variant-numeric:tabular-nums}
.lm-row{box-shadow:inset 0 0 0 1px var(--cf-line)}
.lm-add textarea,.lm-search{background:var(--cf-inset)}
`;

let open: { host: HTMLElement; unmount: () => void } | null = null;

// Escape closes the manager wherever focus is (e.g. after a row was removed).
function onEscape(e: KeyboardEvent): void {
	if (e.key === "Escape" && open) {
		e.stopPropagation();
		closeManager();
	}
}

export function closeManager(): void {
	if (!open) return;
	open.unmount();
	open.host.remove();
	open = null;
	document.removeEventListener("keydown", onEscape, true);
}

export interface ManagerDeps {
	syncNow: () => Promise<SyncStatus | null>;
}

export async function openManager(deps: ManagerDeps, initialTab?: ListName): Promise<void> {
	closeManager();
	const host = document.createElement("sfx-manager");
	const root = host.attachShadow({ mode: "open" });
	const style = document.createElement("style");
	style.textContent = CSS;
	const scrim = document.createElement("div");
	scrim.className = "scrim";
	scrim.setAttribute("style", cfVars());
	const modal = document.createElement("div");
	modal.className = "modal";
	modal.setAttribute("role", "dialog");
	modal.setAttribute("aria-modal", "true");
	modal.setAttribute("aria-label", "Mutes and blocks");
	const head = document.createElement("div");
	head.className = "head";
	const mark = document.createElement("span");
	mark.className = "mark";
	mark.setAttribute("aria-hidden", "true");
	mark.textContent = "✓";
	const title = document.createElement("span");
	title.className = "title";
	title.textContent = "Mutes & blocks";
	const kbd = document.createElement("span");
	kbd.className = "kbd";
	kbd.textContent = "⌥M";
	head.append(mark, title, kbd);
	const close = document.createElement("button");
	close.className = "close";
	close.type = "button";
	close.textContent = "×";
	close.setAttribute("aria-label", "Close");
	close.addEventListener("click", closeManager);
	head.append(close);
	const body = document.createElement("div");
	body.className = "body";
	const hint = document.createElement("div");
	hint.className = "hint";
	hint.textContent =
		"Words, mutes and blocks stay in sync with X · Clearfeed keeps everything on this device.";
	modal.append(head, body, hint);
	scrim.append(modal);
	scrim.addEventListener("click", (e) => {
		if (e.target === scrim) closeManager();
	});
	scrim.addEventListener("keydown", (e) => {
		if (e.key === "Escape") closeManager();
		e.stopPropagation(); // keep X's keyboard shortcuts out while typing
	});
	root.append(style, scrim);
	document.documentElement.append(host);
	const unmount = await mountListsUI(body, {
		initialTab,
		syncNow: async () => {
			const st = await deps.syncNow();
			return st ? describeStatus(st) : null;
		},
		syncStatus: async () => describeStatus(await loadSyncStatus()),
	});
	open = { host, unmount };
	document.addEventListener("keydown", onEscape, true);
	(root.querySelector("textarea") as HTMLTextAreaElement | null)?.focus();
}
