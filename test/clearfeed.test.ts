import { expect, test } from "bun:test";
import { categoryOf } from "../src/content/theme";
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
		phishingAction: "delete",
		finiteFeedLimit: Infinity,
	});
	expect(settings).toEqual({
		...DEFAULT_SETTINGS(),
		lists: { ...DEFAULT_SETTINGS().lists, trustedAccounts: ["alice"] },
	});
	expect(sanitize({ finiteFeedLimit: 9.8 }).finiteFeedLimit).toBe(10);
	expect(sanitize({ finiteFeedLimit: 201 }).finiteFeedLimit).toBe(200);
	expect(sanitize({ finiteFeedLimit: 50.9 }).finiteFeedLimit).toBe(50);
	expect(settings.phishingAction).toBe("hide");
	expect(sanitize({ phishingAction: "label" }).phishingAction).toBe("label");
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
				phishingHidden: 2,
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
			phishingHidden: 2,
			slopHidden: 1,
			ragebaitHidden: 2,
			engagementHidden: 1,
			farmsHidden: 3,
			countryHidden: 3,
			finitePauses: 2,
			postsSeen: 17,
		},
		filteredPosts: 12,
		minutesSaved: 1.2,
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

test("phishing takes the default hide action and co-triggered categories keep their settings", () => {
	const settings = DEFAULT_SETTINGS();
	const post = {
		id: "123",
		authorId: "1",
		authorHandle: "maintainer_help",
		text: "Support is available through the attached link.",
		urls: ["https://help.example/"],
		inReplyToId: "456",
	};
	const account = {
		id: "1",
		handle: "maintainer_help",
		displayName: "Maintainer",
		seenAt: 0,
	};
	const prediction: Prediction = {
		accepted: true,
		label: "spam_bot",
		confidence: 0.995,
		probabilities: {
			clean: 0.005,
			ai_slop: 0,
			ragebait: 0,
			engagement_farm: 0,
			spam_bot: 0.995,
			phishing_scam: 0.99,
		},
		heads: { phishing_scam: 0.99, spam_bot: 0.995, ai_slop: 0, engagement_bait: 0, ragebait: 0 },
		triggers: ["spam_bot", "phishing_scam"],
	};
	const run = (extra: Partial<Parameters<typeof decide>[0]> = {}) =>
		decide(
			{
				settings,
				post,
				account,
				parentText: "Our repository has a new release.",
				opDisplayName: "Maintainer",
				opHandle: "project_maintainer",
				...extra,
			},
			(_post, _account, _taste, _now, context) => {
				expect(context).toEqual({
					authorHandle: "maintainer_help",
					authorDisplayName: "Maintainer",
					parentText: "Our repository has a new release.",
					opDisplayName: "Maintainer",
					opHandle: "project_maintainer",
					urls: post.urls,
				});
				return prediction;
			},
		);
	const filtered = run();
	expect(filtered.visibility).toBe("hide");
	expect(filtered.modelCategory).toBe("phishing_scam");
	expect(filtered.verdict.signals.map((signal) => signal.id)).toEqual([
		"phishing_scam",
		"spam_bot",
	]);
	expect(categoryOf(filtered.verdict, null, filtered.modelCategory)?.text).toBe("Phishing · 0.99");
	expect(run({ inThread: true }).visibility).toBe("fold");
	expect(run({ inThread: true, threadRevealed: true }).visibility).toBe("show");
	expect(run({ isFocal: true }).visibility).toBe("show");
	expect(run({ account: { ...account, youFollow: true } }).visibility).toBe("show");
	settings.phishingAction = "off";
	expect(run().modelCategory).toBe("spam_bot");
	settings.farmAction = "off";
	expect(run()).toMatchObject({ visibility: "show", suppressed: true });
	settings.phishingAction = "label";
	expect(run()).toMatchObject({
		visibility: "show",
		modelCategory: "phishing_scam",
		suppressed: false,
	});
});
