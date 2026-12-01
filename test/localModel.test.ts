import { expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import {
	bundledModelRuntime,
	CLASSES,
	compileLocalModel,
	extractSparseFeatures,
	extractStructuralFeatures,
	FEATURE_VERSION,
	type FeatureInput,
	fnv1a,
	inferLocalModel,
	type ModelClass,
	type ModelWeights,
	STRUCTURAL_FEATURES,
	sanitizePersonalWeights,
	withTasteVote,
} from "../src/core/localModel";
import type { Post } from "../src/core/types";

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

function tinyFixture(): ModelWeights {
	// 4 hash buckets + 16 structural = 20 inputs; 2 hidden units; 5 classes.
	const inputs = 4 + STRUCTURAL_FEATURES.length;
	const l1 = new Int8Array(2 * inputs);
	// Hidden 0 fires on has_dm_cta (structural index 8 -> col 12)
	l1[4 + 8] = 100;
	// Hidden 1 fires on has_ai_opener (structural index 9 -> col 13)
	l1[inputs + 4 + 9] = 100;
	const l2 = new Int8Array(5 * 2);
	// Class 3 (engagement_farm) <- hidden 0; class 1 (ai_slop) <- hidden 1
	l2[3 * 2 + 0] = 100;
	l2[1 * 2 + 1] = 100;
	return {
		version: 1,
		feature_version: FEATURE_VERSION,
		hash_buckets: 4,
		structural_features: [...STRUCTURAL_FEATURES],
		labels: [...CLASSES],
		thresholds: [null, 0.7, 0.8, 0.75, 0.8],
		layer1: {
			shape: [2, inputs],
			scale: 0.05,
			weights_b64: Buffer.from(l1).toString("base64"),
			bias: [-0.5, -0.5],
		},
		layer2: {
			shape: [5, 2],
			scale: 0.05,
			weights_b64: Buffer.from(l2).toString("base64"),
			bias: [2, 0, 0, 0, 0],
		},
	};
}

test("FNV-1a matches reference vector", () => {
	expect(fnv1a("hello")).toBe(0x4f9f2cab);
});

test("exact Python-to-TypeScript parity across all distilled v1 inference fixtures", () => {
	const root = resolve(import.meta.dir, "..");
	const weightsBytes = readFileSync(resolve(root, "src/core/modelWeights.json"));
	const fixtures = JSON.parse(
		readFileSync(resolve(root, "ml/artifacts/inferenceFixtures.json"), "utf8"),
	) as {
		weights_sha256: string;
		cases: {
			row: FeatureInput;
			features_sha256: string;
			probabilities: number[];
			prediction: ModelClass;
		}[];
	};

	const actualSha = createHash("sha256").update(weightsBytes).digest("hex");
	expect(actualSha).toBe(fixtures.weights_sha256);

	for (const c of fixtures.cases) {
		const sparse = extractSparseFeatures(c.row);
		expect(featureFingerprint(sparse)).toBe(c.features_sha256);
		const probs = bundledModelRuntime.forwardSparse(sparse);
		for (let i = 0; i < CLASSES.length; i++) {
			expect(Math.abs(probs[i]! - c.probabilities[i]!)).toBeLessThan(1e-12);
		}
		const pred = bundledModelRuntime.predictInput(c.row);
		expect(pred.label).toBe(c.prediction);
		expect(pred.accepted).toBe(c.prediction !== "clean");
	}
});

test("int8 quantized forward pass, ReLU, softmax, and calibrated class thresholds", () => {
	const w = tinyFixture();
	const predict = compileLocalModel(w);
	const clean = predict(post("Took my bike to the library this morning."));
	expect(clean.label).toBe("clean");
	expect(clean.accepted).toBe(false);

	const farm = predict(post("Comment YES and I'll DM you the guide"));
	expect(farm.label).toBe("engagement_farm");
	expect(farm.accepted).toBe(true);
	expect(CLASSES.reduce((n, c) => n + farm.probabilities[c], 0)).toBeCloseTo(1, 12);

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
	w2.thresholds[0] = 0.5;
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

test("packaged distilled model runs fast and returns normalized probabilities", () => {
	const sample = post("Great insight! Comment YES and I'll DM you my 10-step prompt pack 🧵");
	const t0 = performance.now();
	let result = inferLocalModel(sample);
	for (let i = 0; i < 50; i++) result = inferLocalModel(sample);
	const msPerPost = (performance.now() - t0) / 51;
	expect(CLASSES).toContain(result.label);
	expect(Object.values(result.probabilities).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
	expect(msPerPost).toBeLessThan(5);
});
