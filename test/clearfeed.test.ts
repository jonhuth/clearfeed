import { expect, test } from "bun:test";
import { decide } from "../src/core/decide";
import type { Prediction } from "../src/core/localModel";
import { computeWeeklyReceipt } from "../src/shared/receipt";
import { DEFAULT_SETTINGS, sanitize } from "../src/shared/settings";

test("old settings retain lists and acquire conservative defaults", () => {
	const settings = sanitize({
		lists: { trustedAccounts: ["@Alice"] },
		localAiEnabled: "false",
		defaultListUrl: "https://x.com.evil/i/lists/1",
		ragebaitAction: "delete",
		finiteFeedLimit: Infinity,
	});
	expect(settings).toEqual({
		...DEFAULT_SETTINGS(),
		lists: { ...DEFAULT_SETTINGS().lists, trustedAccounts: ["alice"] },
	});
	expect(sanitize({ finiteFeedLimit: 9.8 }).finiteFeedLimit).toBe(10);
	expect(sanitize({ finiteFeedLimit: 201 }).finiteFeedLimit).toBe(200);
	expect(sanitize({ finiteFeedLimit: 50.9 }).finiteFeedLimit).toBe(50);
	expect(sanitize({ defaultListUrl: "https://x.com/i/lists/123/" }).defaultListUrl).toBe(
		"https://x.com/i/lists/123",
	);
	for (const url of [
		"https://x.com@other.example/i/lists/1",
		"http://x.com/i/lists/1",
		"https://x.com/i/lists/1?next=other",
	])
		expect(sanitize({ defaultListUrl: url }).defaultListUrl).toBe("");
});

test("receipt includes exactly seven UTC dates and estimates six seconds per filtered post", () => {
	const result = computeWeeklyReceipt(
		{
			"2026-11-24": { slopHidden: 500 },
			"2026-11-25": { farmsHidden: 3, postsSeen: 2 },
			"2026-12-01": {
				slopHidden: 1,
				ragebaitHidden: 2,
				engagementHidden: 1,
				countryHidden: 3,
				finitePauses: 2,
				postsSeen: 15,
			},
			"2026-12-02": { countryHidden: 200 },
		},
		Date.parse("2026-12-01T23:59:59Z"),
	);
	expect(result).toEqual({
		totals: {
			slopHidden: 1,
			ragebaitHidden: 2,
			engagementHidden: 1,
			farmsHidden: 3,
			countryHidden: 3,
			finitePauses: 2,
			postsSeen: 17,
		},
		minutesSaved: 1,
	});
});

for (const [label, setting] of [
	["ragebait", "ragebaitAction"],
	["engagement_farm", "engagementAction"],
] as const) {
	test(`${label} uses its action and respects trust, priority and lists`, () => {
		const settings = DEFAULT_SETTINGS();
		const post = { id: "123", authorHandle: "alice", authorId: "1", text: "Ordinary prose." };
		const prediction: Prediction = {
			accepted: true,
			label,
			confidence: 0.91,
			probabilities: {
				clean: 0.09,
				ai_slop: 0,
				ragebait: 0,
				engagement_farm: 0,
				spam_bot: 0,
				[label]: 0.91,
			},
		};
		const run = (extra: Partial<Parameters<typeof decide>[0]> = {}) =>
			decide({ settings, post, ...extra }, () => prediction);
		expect(run().visibility).toBe("collapse");
		expect(run().summary).toContain("0.91");
		settings[setting] = "hide";
		expect(run().visibility).toBe("hide");
		expect(run({ inThread: true }).visibility).toBe("fold");
		expect(run({ priorityReply: true }).visibility).toBe("show");
		settings[setting] = "label";
		expect(run().visibility).toBe("show");
		expect(run().suppressed).toBe(false);
		settings[setting] = "off";
		expect(run().visibility).toBe("show");
		expect(run().suppressed).toBe(true);
		settings.localAiEnabled = false;
		expect(run().verdict.signals).toEqual([]);
		settings.localAiEnabled = true;
		settings.lists.trustedAccounts = ["alice"];
		expect(
			decide({ post, settings }, () => {
				throw Error("scored trusted account");
			}).visibility,
		).toBe("show");
		settings.lists.blockedAccounts = ["alice"];
		expect(run().visibility).toBe("hide");
		expect(run({ isFocal: true }).visibility).toBe("show");
	});
}
