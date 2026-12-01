// Popup: every setting and list one or two taps away. Writes settings to
// storage; content scripts react via storage.onChanged.
// Tabs: Sanity (anti-dopamine + declutter) · Filter (local AI, countries) ·
// Lists (mutes/blocks + X sync) · Receipt (weekly sanity receipt).

import {
	CALM_PRESET,
	DECLUTTER_KEY,
	DEFAULT_DECLUTTER,
	type DeclutterState,
	type Group,
	loadDeclutter,
	saveDeclutter,
	TOGGLES,
} from "../content/declutter";
import { ABOUT_BUCKET_PREFIX, clearAboutCache, readAboutCache } from "../content/store";
import { describeStatus, loadSyncStatus, XSYNC_KEY } from "../content/xsync";
import { BLOC_LABEL, type Bloc, resolvePlace } from "../core/country";
import { FEEDBACK_KEY, loadFeedback } from "../shared/feedback";
import { LISTS_CSS, mountListsUI } from "../shared/listsUI";
import { computeWeeklyReceipt, loadReceipt, RECEIPT_KEY } from "../shared/receipt";
import {
	loadSettings,
	SETTINGS_KEY,
	type Settings,
	sanitize,
	sanitizeListUrl,
	saveSettings,
	toggleEntry,
} from "../shared/settings";

let settings: Settings;
let declutter: DeclutterState = DEFAULT_DECLUTTER();
const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

function el<K extends keyof HTMLElementTagNameMap>(
	tag: K,
	props: Partial<HTMLElementTagNameMap[K]> & { dataset?: Record<string, string> } = {},
	...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
	const node = document.createElement(tag);
	const { dataset, ...rest } = props;
	Object.assign(node, rest);
	if (dataset) Object.assign(node.dataset, dataset);
	node.append(...children);
	return node;
}

async function save(mutate: (s: Settings) => void): Promise<void> {
	mutate(settings);
	settings = await saveSettings(settings);
	render();
}

// ── Tabs ──────────────────────────────────────────────────────────────────

const tabs = [...document.querySelectorAll<HTMLButtonElement>('[role="tab"]')];
function activate(tab: HTMLButtonElement): void {
	for (const t of tabs) {
		const on = t === tab;
		t.setAttribute("aria-selected", String(on));
		t.tabIndex = on ? 0 : -1;
		const panel = $(`tab-${t.dataset.tab}`);
		panel.hidden = !on;
		panel.classList.toggle("active", on);
	}
	if (tab.dataset.tab === "receipt") void renderReceipt();
	try {
		localStorage.setItem("sfx-tab", tab.dataset.tab ?? "");
	} catch {
		/* ignore */
	}
}
for (const tab of tabs) {
	tab.addEventListener("click", () => activate(tab));
	tab.addEventListener("keydown", (e) => {
		const i = tabs.indexOf(tab);
		const next =
			e.key === "ArrowRight"
				? (i + 1) % tabs.length
				: e.key === "ArrowLeft"
					? (i - 1 + tabs.length) % tabs.length
					: -1;
		if (next < 0) return;
		e.preventDefault();
		tabs[next]!.focus();
		activate(tabs[next]!);
	});
}

// ── Switches & segmented controls ─────────────────────────────────────────

type BoolKey =
	| "enabled"
	| "showFlags"
	| "syncWithX"
	| "localAiEnabled"
	| "finiteFeedEnabled"
	| "hideVanityMetrics"
	| "highSignalReplies"
	| "threadReaderEnabled";

const SWITCHES: [string, BoolKey][] = [
	["enabled-toggle", "enabled"],
	["flags-toggle", "showFlags"],
	["sync-toggle", "syncWithX"],
	["ai-toggle", "localAiEnabled"],
	["finite-toggle", "finiteFeedEnabled"],
	["vanity-toggle", "hideVanityMetrics"],
	["signal-toggle", "highSignalReplies"],
	["reader-toggle", "threadReaderEnabled"],
];
for (const [id, key] of SWITCHES)
	$(id).addEventListener("click", () => void save((s) => (s[key] = !s[key])));

type SegKey =
	| "farmAction"
	| "slopAction"
	| "ragebaitAction"
	| "engagementAction"
	| "sensitivity"
	| "defaultHomeTab"
	| "finiteFeedLimit";

const segGroups = [...document.querySelectorAll<HTMLElement>(".seg[data-setting]")];
for (const group of segGroups) {
	const key = group.dataset.setting as SegKey;
	const numeric = group.dataset.type === "number";
	for (const b of group.querySelectorAll<HTMLButtonElement>("button")) {
		b.addEventListener("click", () => {
			const value = numeric ? Number(b.dataset.value) : b.dataset.value;
			void save((s) => Object.assign(s, { [key]: value }));
		});
	}
}

function renderSegments(): void {
	for (const group of segGroups) {
		const value = String(settings[group.dataset.setting as SegKey]);
		for (const b of group.querySelectorAll<HTMLButtonElement>("button"))
			b.setAttribute("aria-pressed", String(b.dataset.value === value));
	}
}

// ── Sanity tab ────────────────────────────────────────────────────────────

const listInput = $<HTMLInputElement>("list-url");
listInput.addEventListener("change", () => {
	const raw = listInput.value.trim();
	const clean = sanitizeListUrl(raw);
	if (raw && !clean) {
		listInput.setAttribute("aria-invalid", "true");
		$("list-url-status").textContent = "Paste a list link like https://x.com/i/lists/123";
		return;
	}
	listInput.removeAttribute("aria-invalid");
	void save((s) => (s.defaultListUrl = clean));
});

function renderSanity(): void {
	$("finite-limit-wrap").style.opacity = settings.finiteFeedEnabled ? "" : ".55";
	const isList = settings.defaultHomeTab === "list";
	$("list-url-wrap").hidden = !isList;
	if (document.activeElement !== listInput) listInput.value = settings.defaultListUrl;
	if (!listInput.hasAttribute("aria-invalid"))
		$("list-url-status").textContent =
			isList && !settings.defaultListUrl ? "Add a list link to open it instead of Home." : "";
	renderHero();
}

function renderHero(): void {
	const on = TOGGLES.filter((t) => declutter[t.key] === true).length;
	const calmKeys = TOGGLES.filter((t) => t.calm);
	const calm = calmKeys.length > 0 && calmKeys.every((t) => declutter[t.key] === true);
	$("calm-status").textContent = !settings?.enabled
		? "Paused — nothing on X is being changed."
		: calm
			? `Calm is on · ${on} distraction${on === 1 ? "" : "s"} hidden.`
			: on
				? `${on} distraction${on === 1 ? "" : "s"} hidden · Calm hides ${calmKeys.length}.`
				: "Hide ads, trends, Grok, upsells and autoplay at once.";
	$("calm-enable").textContent = calm ? "Calm Preset applied ✓" : "Apply Calm Preset";
	if (!settings) return;
	const pills: [string, string, boolean][] = [
		[
			"Finite",
			settings.finiteFeedEnabled ? `${settings.finiteFeedLimit}` : "off",
			settings.finiteFeedEnabled,
		],
		[
			"Home",
			settings.defaultHomeTab === "off"
				? "For you"
				: settings.defaultHomeTab === "following"
					? "Following"
					: "List",
			settings.defaultHomeTab !== "off",
		],
		["Metrics", settings.hideVanityMetrics ? "hidden" : "shown", settings.hideVanityMetrics],
		[
			"Nudge",
			declutter.dailyLimitMin ? `${declutter.dailyLimitMin}m` : "off",
			declutter.dailyLimitMin > 0,
		],
	];
	$("hero-stats").replaceChildren(
		...pills.map(([k, v, active]) =>
			el(
				"span",
				{ className: `stat-pill${active ? " on" : ""}` },
				`${k} `,
				el("b", { textContent: v }),
			),
		),
	);
}

const GROUPS: Group[] = ["Feed", "Posts", "Sidebar", "Navigation"];
const openGroups = new Set<string>(["Feed", "Posts"]);

async function renderFocus(state?: DeclutterState): Promise<void> {
	const s = state ?? (await loadDeclutter());
	declutter = s;
	const host = $("focus-toggles");
	const section = (name: string, count: string, countOn: boolean, ...body: Node[]) => {
		const d = el("details", { className: "group" });
		d.open = openGroups.has(name);
		d.addEventListener("toggle", () => {
			if (d.open) openGroups.add(name);
			else openGroups.delete(name);
		});
		d.append(
			el(
				"summary",
				{},
				el("span", { textContent: name }),
				el("span", { className: `count${countOn ? " on" : ""}`, textContent: count }),
			),
			...body,
		);
		return d;
	};
	const groups = GROUPS.map((g) => {
		const items = TOGGLES.filter((t) => t.group === g);
		const rows = items.map((t) => {
			const id = `focus-${t.key}`;
			const sw = el("button", { type: "button", className: "switch" });
			sw.setAttribute("role", "switch");
			sw.setAttribute("aria-checked", String(s[t.key] === true));
			sw.setAttribute("aria-labelledby", id);
			sw.addEventListener("click", async () =>
				renderFocus(await saveDeclutter({ [t.key]: !(s[t.key] === true) })),
			);
			const copy = el(
				"div",
				{ className: "row-copy" },
				el("div", { className: "row-label", id, textContent: t.label }),
			);
			if (t.hint) copy.append(el("div", { className: "meta", textContent: t.hint }));
			return el("div", { className: "row" }, copy, sw);
		});
		const on = items.filter((t) => s[t.key] === true).length;
		return section(g, `${on} / ${items.length}`, on > 0, ...rows);
	});
	// Time
	const seg = el("div", { className: "seg accent" });
	seg.setAttribute("role", "group");
	seg.setAttribute("aria-label", "Daily time nudge");
	for (const m of [0, 15, 30, 60, 90]) {
		const b = el("button", { type: "button", textContent: m ? `${m}m` : "Off" });
		b.setAttribute("aria-pressed", String(s.dailyLimitMin === m));
		b.addEventListener("click", async () => renderFocus(await saveDeclutter({ dailyLimitMin: m })));
		seg.append(b);
	}
	const time = section(
		"Time",
		s.dailyLimitMin ? `${s.dailyLimitMin}m / day` : "off",
		s.dailyLimitMin > 0,
		el(
			"div",
			{ className: "row" },
			el(
				"div",
				{ className: "row-copy" },
				el("div", { className: "row-label", textContent: "Daily time nudge" }),
				el("div", { className: "meta", textContent: "A gentle stop after N minutes a day" }),
			),
		),
		el("div", { className: "sub" }, seg),
	);
	host.replaceChildren(...groups, time);
	if (settings) renderHero();
}
$("calm-enable").addEventListener("click", async () =>
	renderFocus(await saveDeclutter(CALM_PRESET())),
);
$("calm-disable").addEventListener("click", async () =>
	renderFocus(await saveDeclutter(DEFAULT_DECLUTTER())),
);

// ── Filter tab ────────────────────────────────────────────────────────────

const SENSITIVITY_NOTE: Record<Settings["sensitivity"], string> = {
	relaxed: "Only flags the obvious. Fewest false alarms.",
	balanced: "Recommended. Misses a bot before it flags a person.",
	strict: "Catches more slop, may occasionally flag a real reply.",
};

function renderHomeBlocs(): void {
	$("home-blocs").replaceChildren(
		...(Object.keys(BLOC_LABEL) as Bloc[]).map((bloc) => {
			const on = settings.homeBlocs.includes(bloc);
			const chip = el("button", {
				type: "button",
				className: "chip",
				textContent: BLOC_LABEL[bloc],
			});
			chip.setAttribute("aria-pressed", String(on));
			chip.addEventListener(
				"click",
				() =>
					void save((s) => {
						s.homeBlocs = on ? s.homeBlocs.filter((b) => b !== bloc) : [...s.homeBlocs, bloc];
					}),
			);
			return chip;
		}),
	);
}

/** Country label → accounts located, computed from the local About cache. */
let countryStats: Record<string, number> = {};
async function loadCountryStats(): Promise<void> {
	countryStats = {};
	try {
		for (const about of (await readAboutCache()).values())
			if (about.basedIn) countryStats[about.basedIn] = (countryStats[about.basedIn] ?? 0) + 1;
	} catch {
		/* storage unavailable */
	}
}

function renderQuickCountries(): void {
	const hidden = new Set(settings.lists.hiddenCountries.map((c) => c.toLowerCase()));
	const totals = new Map<string, { label: string; n: number }>();
	for (const [raw, n] of Object.entries(countryStats)) {
		const p = resolvePlace(raw);
		if (!p || hidden.has(p.name.toLowerCase())) continue;
		const prev = totals.get(p.name);
		totals.set(p.name, { label: `${p.emoji} ${p.name}`, n: (prev?.n ?? 0) + n });
	}
	const top = [...totals.entries()].sort((a, b) => b[1].n - a[1].n).slice(0, 12);
	$("quick-section").hidden = top.length === 0;
	$("quick-countries").replaceChildren(
		...top.map(([name, { label, n }]) => {
			const chip = el("button", {
				type: "button",
				className: "chip",
				textContent: `${label} · ${n}`,
			});
			chip.setAttribute("aria-label", `Hide posts from ${name}`);
			chip.addEventListener(
				"click",
				() => void save((s) => toggleEntry(s, "hiddenCountries", name, true)),
			);
			return chip;
		}),
	);
	const total = Object.values(countryStats).reduce((a, b) => a + b, 0);
	const places = totals.size + hidden.size;
	$("footer-stats").textContent = total
		? `${total.toLocaleString()} accounts located · ${places} ${places === 1 ? "country" : "countries"} · 30-day local cache`
		: "No accounts located yet";
}

$("clear-cache").addEventListener("click", async () => {
	await clearAboutCache();
	countryStats = {};
	renderQuickCountries();
});

// ── Lists tab ─────────────────────────────────────────────────────────────

$("open-manager").addEventListener("click", async () => {
	try {
		const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
		if (tab?.id) await chrome.tabs.sendMessage(tab.id, { type: "openManager" });
		window.close();
	} catch {
		$("manager-status").textContent = "Open x.com first, then try again.";
	}
});
$("sync-now").addEventListener("click", async () => {
	$("sync-status").textContent = "Syncing with X…";
	try {
		const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
		const res = tab?.id ? await chrome.tabs.sendMessage(tab.id, { type: "syncNow" }) : null;
		$("sync-status").textContent = res?.status
			? describeStatus(res.status)
			: "Open x.com in this tab to sync.";
	} catch {
		$("sync-status").textContent = "Open x.com in this tab to sync.";
	}
});
async function renderSyncStatus(): Promise<void> {
	$("sync-status").textContent = settings.syncWithX
		? describeStatus(await loadSyncStatus())
		: "Local only.";
}

// ── Receipt tab ───────────────────────────────────────────────────────────

const RECEIPT_LINES = [
	["slopHidden", "AI slop hidden"],
	["ragebaitHidden", "Ragebait blocked"],
	["engagementHidden", "Engagement bait filtered"],
	["farmsHidden", "Farms & bots blocked"],
	["countryHidden", "Off-region posts hidden"],
	["finitePauses", "Finite Feed pauses"],
] as const;

function formatReclaimed(minutes: number): string {
	if (minutes < 1) return minutes > 0 ? "< 1 min" : "0 min";
	if (minutes < 60) return `${Math.round(minutes)} min`;
	const h = minutes / 60;
	return `${h < 10 ? h.toFixed(1) : Math.round(h)} hr${h >= 1.05 ? "s" : ""}`;
}

let receiptText = "";
async function renderReceipt(): Promise<void> {
	const now = Date.now();
	const { totals, minutesSaved } = computeWeeklyReceipt(await loadReceipt(), now);
	const fmt = (n: number) => n.toLocaleString();
	$("r-lines").replaceChildren(
		...RECEIPT_LINES.map(([key, label]) =>
			el(
				"li",
				{ className: "r-line" },
				el("span", { className: "lbl", textContent: label }),
				el("span", { className: "lead" }),
				el("span", { className: "val", textContent: fmt(totals[key]) }),
			),
		),
	);
	const filtered =
		totals.slopHidden +
		totals.ragebaitHidden +
		totals.engagementHidden +
		totals.farmsHidden +
		totals.countryHidden;
	$("r-total").textContent = fmt(filtered);
	const reclaimed = formatReclaimed(minutesSaved);
	$("r-time").textContent = reclaimed;
	$("r-seen").textContent = totals.postsSeen
		? `${fmt(totals.postsSeen)} posts read on purpose`
		: "Browse x.com and your receipt fills in";
	const day = (t: number) =>
		new Date(t).toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
	const start = now - 6 * 86_400_000;
	$("r-range").textContent =
		`${day(start)} – ${day(now)}, ${new Date(now).getUTCFullYear()}`.toUpperCase();
	// Receipt number: ISO-ish week of the year, stable for the week.
	const jan1 = Date.UTC(new Date(now).getUTCFullYear(), 0, 1);
	const week = Math.floor((now - jan1) / (7 * 86_400_000)) + 1;
	$("r-no").textContent = `${new Date(now).getUTCFullYear() % 100}${String(week).padStart(2, "0")}`;
	receiptText = [
		"My Clearfeed week 🧘",
		"",
		...RECEIPT_LINES.filter(([key]) => totals[key] > 0).map(
			([key, label]) => `${label}: ${fmt(totals[key])}`,
		),
		`Total filtered: ${fmt(filtered)}`,
		`Time reclaimed: ~${reclaimed}`,
		"",
		"100% on-device · zero tracking",
	].join("\n");
}

$("copy-receipt").addEventListener("click", async () => {
	// Keep clipboard write synchronous with the click gesture so Safari/WebKit allows it.
	const text = receiptText;
	let ok = false;
	try {
		await navigator.clipboard.writeText(text);
		ok = true;
	} catch {
		const ta = el("textarea", { value: text });
		ta.style.cssText = "position:fixed;opacity:0";
		document.body.append(ta);
		ta.select();
		try {
			ok = document.execCommand("copy");
		} catch {
			/* ignore */
		}
		ta.remove();
	}
	$("copy-status").textContent = ok ? "Copied — ready to share." : "Couldn’t copy on this device.";
	setTimeout(() => {
		$("copy-status").textContent = "";
	}, 2500);
});

// ── Misc ──────────────────────────────────────────────────────────────────

$("onboarding-dismiss").addEventListener(
	"click",
	() => void save((s) => (s.onboardingDismissed = true)),
);
$("export-feedback").addEventListener("click", async () => {
	const fb = await loadFeedback();
	const blob = new Blob(
		[JSON.stringify({ exportedAt: new Date().toISOString(), feedback: fb }, null, 2)],
		{ type: "application/json" },
	);
	const a = document.createElement("a");
	a.href = URL.createObjectURL(blob);
	a.download = "clearfeed-feedback.json";
	a.click();
	setTimeout(() => URL.revokeObjectURL(a.href), 5000);
});

async function renderFeedbackCount(): Promise<void> {
	const n = Object.keys(await loadFeedback()).length;
	$("export-feedback").textContent = n ? `Export feedback (${n})` : "Export feedback";
}

function render(): void {
	for (const [id, key] of SWITCHES) $(id).setAttribute("aria-checked", String(settings[key]));
	document.body.classList.toggle("off", !settings.enabled);
	$("enabled-label").textContent = settings.enabled ? "Clearfeed on" : "Clearfeed paused";
	void renderSyncStatus();
	$("onboarding").hidden = settings.onboardingDismissed;
	$("sensitivity-note").textContent = SENSITIVITY_NOTE[settings.sensitivity];
	renderSegments();
	renderSanity();
	renderHomeBlocs();
	renderQuickCountries();
}

let statsTimer: ReturnType<typeof setTimeout> | null = null;

chrome.storage.onChanged.addListener((changes, area) => {
	if (area !== "local") return;
	if (changes[FEEDBACK_KEY]) void renderFeedbackCount();
	if (changes[XSYNC_KEY]) void renderSyncStatus();
	if (changes[DECLUTTER_KEY]) void renderFocus();
	if (changes[RECEIPT_KEY] && !$("tab-receipt").hidden) void renderReceipt();
	if (changes[SETTINGS_KEY]) {
		settings = sanitize(changes[SETTINGS_KEY].newValue);
		render();
	}
	// Cache writes only refresh the quick-hide chips, never the list inputs.
	if (Object.keys(changes).some((k) => k.startsWith(ABOUT_BUCKET_PREFIX)) && !statsTimer) {
		statsTimer = setTimeout(async () => {
			statsTimer = null;
			await loadCountryStats();
			renderQuickCountries();
		}, 500);
	}
});

async function init(): Promise<void> {
	settings = await loadSettings();
	await loadCountryStats();
	render();
	try {
		const saved = localStorage.getItem("sfx-tab");
		const tab = tabs.find((t) => t.dataset.tab === saved);
		if (tab) activate(tab);
	} catch {
		/* ignore */
	}
	void renderFeedbackCount();
	await renderFocus();
	const css = document.createElement("style");
	css.textContent = LISTS_CSS;
	// Keep the shared list styles below the Clearfeed overrides in popup.html.
	document.head.prepend(css);
	await mountListsUI($("lists"));
}

void init();
