import { expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { decide } from "../src/core/decide";
import {
	bundledModelRuntime,
	CLASSES,
	compileLocalModel,
	extractSparseFeatures,
	extractStructuralFeatures,
	FEATURE_VERSION,
	type FeatureInput,
	fnv1a,
	HEADS,
	type Head,
	inferLocalModel,
	type ModelClass,
	type ModelWeights,
	STRUCTURAL_FEATURES,
	sanitizePersonalWeights,
	withTasteVote,
} from "../src/core/localModel";
import type { Post } from "../src/core/types";
import { DEFAULT_SETTINGS } from "../src/shared/settings";

const post = (text: string): Post => ({ id: "1", authorId: "2", authorHandle: "test", text });

function featureFingerprint(sparse: readonly (readonly [number, number])[]): string {
	const buf = Buffer.alloc(sparse.length * 6);
	for (let i = 0; i < sparse.length; i++) {
		const [idx, val] = sparse[i]!;
		buf.writeUInt16LE(idx, i * 6);
		buf.writeFloatLE(val, i * 6 + 2);
	}
	return createHash("sha256").update(buf).digest("hex");
}

function packWeights(weights: Int8Array): string {
	const bytes = new Uint8Array(Math.ceil((weights.length * 7) / 8));
	for (let i = 0; i < weights.length; i++) {
		const offset = i * 7;
		const index = offset >> 3;
		const shift = offset & 7;
		const code = weights[i]! & 127;
		bytes[index] = bytes[index]! | (code << shift);
		if (shift > 1) bytes[index + 1] = bytes[index + 1]! | (code >> (8 - shift));
	}
	return Buffer.from(bytes).toString("base64");
}

function tinyFixture(): ModelWeights {
	const buckets = 4096;
	const inputs = buckets + STRUCTURAL_FEATURES.length;
	const hidden = 128;
	const l1 = new Int8Array(hidden * inputs);
	l1[buckets + STRUCTURAL_FEATURES.indexOf("has_dm_cta")] = 60;
	l1[inputs + buckets + STRUCTURAL_FEATURES.indexOf("has_ai_opener")] = 60;
	const l2 = new Int8Array(HEADS.length * hidden);
	l2[HEADS.indexOf("engagement_bait") * hidden] = 60;
	l2[HEADS.indexOf("ai_slop") * hidden + 1] = 60;
	return {
		version: 2,
		weight_bits: 7,
		feature_version: FEATURE_VERSION,
		hash_buckets: buckets,
		structural_features: [...STRUCTURAL_FEATURES],
		labels: [...HEADS],
		thresholds: [0.8, 0.8, 0.7, 0.75, 0.8],
		temperatures: [1, 1, 1, 1, 1],
		trees: [[], []],
		layer1: {
			shape: [hidden, inputs],
			scale: 0.1,
			weights_b64: packWeights(l1),
			bias: Array.from({ length: hidden }, (_, i) => (i < 2 ? -0.5 : 0)),
		},
		layer2: {
			shape: [HEADS.length, hidden],
			scale: 0.02,
			weights_b64: packWeights(l2),
			bias: HEADS.map(() => -2),
		},
	};
}

test("FNV-1a matches reference vector", () => {
	expect(fnv1a("hello")).toBe(0x4f9f2cab);
});

test("exact Python-to-TypeScript parity across all distilled v2 inference fixtures", () => {
	const root = resolve(import.meta.dir, "..");
	const weightsBytes = readFileSync(resolve(root, "src/core/modelWeights.json"));
	expect(
		weightsBytes.equals(readFileSync(resolve(root, "ml/v2/artifacts/modelWeights.json"))),
	).toBe(true);
	expect(weightsBytes.byteLength).toBeLessThan(650_000);
	const fixtures = JSON.parse(
		readFileSync(resolve(root, "ml/v2/artifacts/inferenceFixtures.json"), "utf8"),
	) as {
		weights_sha256: string;
		cases: {
			row: FeatureInput;
			features_sha256: string;
			probabilities: number[];
			prediction: ModelClass;
			triggers: Head[];
		}[];
	};

	const actualSha = createHash("sha256").update(weightsBytes).digest("hex");
	expect(actualSha).toBe(fixtures.weights_sha256);

	for (const c of fixtures.cases) {
		const sparse = extractSparseFeatures(c.row);
		expect(featureFingerprint(sparse)).toBe(c.features_sha256);
		const probs = bundledModelRuntime.forwardSparse(sparse);
		const pred = bundledModelRuntime.predictInput(c.row);
		for (const [i, head] of HEADS.entries()) {
			const expected = c.probabilities[i]!;
			expect(Math.abs(probs[i]! - expected)).toBeLessThan(1e-12);
			expect(Math.abs(pred.heads[head] - expected)).toBeLessThan(1e-12);
		}
		expect(pred.label).toBe(c.prediction);
		expect(pred.triggers).toEqual(c.triggers);
		expect(pred.accepted).toBe(c.prediction !== "clean");
	}
});

test("packed int8 forward pass, ReLU, independent sigmoids, and calibrated head thresholds", () => {
	const w = tinyFixture();
	const predict = compileLocalModel(w);
	const clean = predict(post("Took my bike to the library this morning."));
	expect(clean.label).toBe("clean");
	expect(clean.accepted).toBe(false);

	const farm = predict(post("Great insight. Comment YES and I'll DM you the guide"));
	expect(farm.label).toBe("ai_slop");
	expect(farm.accepted).toBe(true);
	expect(farm.triggers).toEqual(["ai_slop", "engagement_bait"]);
	expect(farm.heads.ai_slop + farm.heads.engagement_bait).toBeGreaterThan(1);

	w.thresholds[3] = 0.99999999999;
	const strict = compileLocalModel(w)(post("Comment YES and I'll DM you the guide"));
	expect(strict.label).toBe("clean");
	expect(strict.accepted).toBe(false);
});

test("invalid layer shapes, byte lengths, or contract mismatches fail on compile", () => {
	const w = tinyFixture();
	w.layer1.weights_b64 = "AAAA";
	expect(() => compileLocalModel(w)).toThrow();
	const w2 = tinyFixture();
	w2.thresholds[0] = Number.NaN;
	expect(() => compileLocalModel(w2)).toThrow();
	const w3 = tinyFixture();
	w3.feature_version = "wrong";
	expect(() => compileLocalModel(w3)).toThrow();
});

test("structural features handle missing metadata and extract reply/link/account cues", () => {
	const p = {
		...post("Great insight! Comment YES and I'll DM https://example.com #ai @dev !!"),
		inReplyToId: "5",
	};
	const a = {
		id: "2",
		handle: "test",
		seenAt: 0,
		blueVerified: true,
		followers: 20,
		following: 80,
	};
	expect(extractStructuralFeatures(p, a)).toMatchObject({
		exclamation_count: 3,
		hashtag_count: 1,
		mention_count: 1,
		has_dm_cta: 1,
		has_ai_opener: 1,
		is_reply: 1,
		has_link: 1,
		follow_ratio: 0.8,
		blue_verified: 1,
	});
	expect(Object.values(extractStructuralFeatures(post(""))).every((x) => Number.isFinite(x))).toBe(
		true,
	);
});

test("expanded links replace X wrappers and OP lookalikes require different accounts", () => {
	const buckets = 4096;
	const features = (input: FeatureInput) => new Map(extractSparseFeatures(input));
	const index = (feature: (typeof STRUCTURAL_FEATURES)[number]) =>
		buckets + STRUCTURAL_FEATURES.indexOf(feature);
	const input: FeatureInput = {
		text: "Contact our support agent to recover your wallet https://t.co/z3J8",
		urls: ["https://verify-wallet.example/recovery"],
		is_reply: true,
		author_handle: "kai_help92",
		author_display_name: "Kai Patel ✅",
		op_handle: "kaipatel",
		op_display_name: "KAI PATEL",
	};
	const result = features(input);
	expect(result.get(index("op_name_impersonation"))).toBe(1);
	expect(result.get(index("has_support_impersonation_lure"))).toBe(1);
	expect(result.get(index("has_suspicious_host"))).toBe(1);
	expect(result.get(index("url_count"))).toBe(1);
	expect(result.has(index("has_shortener_url"))).toBe(false);
	expect(features({ ...input, op_handle: "@KAI_HELP92" }).has(index("op_name_impersonation"))).toBe(
		false,
	);
	expect(features({ ...input, urls: undefined }).get(index("has_shortener_url"))).toBe(1);
});

test("bundled heads auto-hide a wallet lure and leave a builder's technical link visible", () => {
	const settings = DEFAULT_SETTINGS();
	const scam = post(
		"Claim your airdrop now. Connect your wallet and sign this transaction: https://verify-wallet.example/claim/771",
	);
	const hide = decide({ post: scam, settings });
	expect(hide.modelCategory).toBe("phishing_scam");
	expect(hide.visibility).toBe("hide");
	expect(decide({ post: scam, settings, isFocal: true }).visibility).toBe("show");
	const builder = {
		...post(
			"I rebased the stack onto LLVM 19 and traced a miscompile to vector widening. Repro: https://github.com/llvm/llvm-project",
		),
		authorHandle: "build_tools1993",
	};
	expect(inferLocalModel(builder).triggers).toEqual([]);
	expect(decide({ post: builder, settings }).visibility).toBe("show");
});

test("bundled model boosts OP impersonation and can trigger phishing and spam together", () => {
	const help = {
		...post("I can help recover your funds. Send your case ID to our support agent."),
		authorHandle: "maya_help_78",
		inReplyToId: "op",
	};
	const context = {
		opHandle: "maya_chen",
		opDisplayName: "MAYA CHEN",
		parentText: "Did anyone else lose funds after the bridge failed?",
	};
	const helpAccount = {
		id: "2",
		handle: help.authorHandle,
		displayName: "Maya Chen ✅",
		seenAt: 0,
	};
	const mimic = inferLocalModel(help, helpAccount, undefined, undefined, context);
	const genuineName = inferLocalModel(
		help,
		{ ...helpAccount, displayName: "Recovery Desk" },
		undefined,
		undefined,
		context,
	);
	expect(mimic.heads.phishing_scam).toBeGreaterThan(genuineName.heads.phishing_scam);
	expect(mimic.triggers).toContain("phishing_scam");

	const bulk = bundledModelRuntime.predictInput({
		text: "Follow my page for guaranteed profits! I keep sending the same deal to everyone. Verify your wallet at https://claim-wallet.example.",
		is_reply: true,
		author_handle: "supportdesk82911",
		followers: 9,
		following: 4242,
	});
	expect(bulk.triggers).toContain("phishing_scam");
	expect(bulk.triggers).toContain("spam_bot");
	expect(bulk.label).toBe("phishing_scam");
});

test("personal head transfers votes between similar posts and reversing or clearing restores odds", () => {
	const predict = compileLocalModel(tinyFixture());
	const p = post("Comment YES and I'll DM you the PDF!");
	const baseline = predict(p).probabilities.clean;
	const fine = withTasteVote({}, "one", p, undefined, "fine");
	const spam = withTasteVote(fine, "one", p, undefined, "spam");
	expect(predict({ ...p, id: "another" }, undefined, fine).probabilities.clean).toBeGreaterThan(
		baseline,
	);
	expect(predict(p, undefined, spam).probabilities.clean).toBeLessThan(baseline);
	expect(withTasteVote(spam, "one", p, undefined, "spam")).toEqual(spam);
	expect(
		predict(p, undefined, withTasteVote(spam, "one", p, undefined, null)).probabilities.clean,
	).toBe(baseline);
	expect(sanitizePersonalWeights(JSON.parse(JSON.stringify(fine)))).toEqual(fine);
	expect(
		sanitizePersonalWeights({ coefficients: [Infinity], votes: [] }).coefficients?.every(
			(x) => x === 0,
		),
	).toBe(true);
});

test("packaged distilled model runs fast and returns valid independent probabilities", () => {
	const sample = post("Great insight! Comment YES and I'll DM you my 10-step prompt pack 🧵");
	const t0 = performance.now();
	let result = inferLocalModel(sample);
	for (let i = 0; i < 50; i++) result = inferLocalModel(sample);
	const msPerPost = (performance.now() - t0) / 51;
	expect(CLASSES).toContain(result.label);
	expect(Object.values(result.heads).every((p) => Number.isFinite(p) && p >= 0 && p <= 1)).toBe(
		true,
	);
	expect(msPerPost).toBeLessThan(5);
});
