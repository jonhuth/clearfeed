import { isModelSignal, type ModelCategory, type Verdict } from "../core/score";

// Clearfeed in-page design tokens. X picks its own theme (Default / Dim /
// Lights out), so we follow the page background, not the OS preference.

export function pageIsDark(): boolean {
	const m = document.body
		? getComputedStyle(document.body).backgroundColor.match(/\d+/g)?.map(Number)
		: undefined;
	// Transparent body (rgba(0,0,0,0)) carries no information; fall back to the OS.
	if (m && m.length >= 3 && !(m.length >= 4 && m[3] === 0))
		return (m[0]! + m[1]! + m[2]!) / 3 < 128;
	return matchMedia("(prefers-color-scheme: dark)").matches;
}

/** CSS custom properties for shadow-root surfaces (menu, manager, overlays). */
export function cfVars(dark = pageIsDark()): string {
	return dark
		? [
				"--cf-bg:#0B1218",
				"--cf-surface:#111B24",
				"--cf-surface-2:#16222D",
				"--cf-inset:#0E171F",
				"--cf-fg:#F1F5F9",
				"--cf-muted:#94A3B8",
				"--cf-faint:#7E91A7",
				"--cf-line:rgba(148,163,184,.14)",
				"--cf-line-strong:rgba(148,163,184,.26)",
				"--cf-hover:rgba(148,163,184,.08)",
				"--cf-accent:#2DD4BF",
				"--cf-accent-ink:#042F2E",
				"--cf-accent-soft:rgba(45,212,191,.12)",
				"--cf-accent-line:rgba(45,212,191,.34)",
				"--cf-amber:#F59E0B",
				"--cf-amber-soft:rgba(245,158,11,.14)",
				"--cf-coral:#FB7185",
				"--cf-coral-soft:rgba(251,113,133,.14)",
				"--cf-glass:rgba(17,27,36,.82)",
				"--cf-scrim:rgba(2,6,10,.55)",
				"--cf-shadow:0 18px 48px rgba(0,0,0,.45),0 0 0 1px rgba(148,163,184,.14)",
			].join(";")
		: [
				"--cf-bg:#F8FAFC",
				"--cf-surface:#FFFFFF",
				"--cf-surface-2:#F1F5F9",
				"--cf-inset:#F1F5F9",
				"--cf-fg:#0F172A",
				"--cf-muted:#475569",
				"--cf-faint:#64748B",
				"--cf-line:rgba(15,23,42,.09)",
				"--cf-line-strong:rgba(15,23,42,.18)",
				"--cf-hover:rgba(15,23,42,.05)",
				"--cf-accent:#0F766E",
				"--cf-accent-ink:#FFFFFF",
				"--cf-accent-soft:rgba(15,118,110,.09)",
				"--cf-accent-line:rgba(15,118,110,.3)",
				"--cf-amber:#B45309",
				"--cf-amber-soft:rgba(217,119,6,.1)",
				"--cf-coral:#BE123C",
				"--cf-coral-soft:rgba(190,18,60,.08)",
				"--cf-glass:rgba(255,255,255,.84)",
				"--cf-scrim:rgba(15,23,42,.28)",
				"--cf-shadow:0 18px 48px rgba(15,23,42,.16),0 0 0 1px rgba(15,23,42,.08)",
			].join(";");
}

export const CF_FONT =
	'-apple-system,BlinkMacSystemFont,"SF Pro Text","SF Pro",Inter,system-ui,"Segoe UI",Roboto,sans-serif';

/** Tag <html> so page-level CSS (chips, bars) can pick light/dark tones. */
export function syncPageTheme(): void {
	const theme = pageIsDark() ? "dark" : "light";
	if (document.documentElement.dataset.cfTheme !== theme)
		document.documentElement.dataset.cfTheme = theme;
}

export type Tone = "amber" | "teal" | "slate" | "coral";
export interface Category {
	text: string;
	tone: Tone;
	/** Score-based (votable) rather than list-based. */
	scored: boolean;
}

const MODEL_CATEGORY: Record<ModelCategory, [string, Tone]> = {
	phishing_scam: ["Phishing", "coral"],
	ragebait: ["Ragebait", "amber"],
	ai_slop: ["AI slop", "teal"],
	engagement_farm: ["Engagement bait", "slate"],
	spam_bot: ["Bot", "coral"],
};

/** Explainable category for a post: the model's class (with confidence) or the rule label. */
export function categoryOf(
	verdict: Verdict | null,
	muted: string | null,
	category?: ModelCategory,
): Category | null {
	if (muted) return { text: "Muted", tone: "slate", scored: false };
	if (!verdict || (verdict.label !== "slop" && verdict.label !== "farm")) return null;
	const model = verdict.signals
		.filter(isModelSignal)
		.find((signal) => category === undefined || signal.id === category);
	if (model) {
		const [name, tone] = MODEL_CATEGORY[model.id];
		return { text: `${name} · ${model.confidence.toFixed(2)}`, tone, scored: true };
	}
	return verdict.label === "farm"
		? { text: "Farm", tone: "coral", scored: true }
		: { text: "Slop", tone: "teal", scored: true };
}
