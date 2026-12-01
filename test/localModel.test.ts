import { expect, test } from "bun:test";
import {
	CLASSES,
	compileLocalModel,
	extractStructuralFeatures,
	inferLocalModel,
	type ModelWeights,
	projectNgrams,
	sanitizePersonalWeights,
	withTasteVote,
} from "../src/core/localModel";
import type { Post } from "../src/core/types";

const post = (text: string): Post => ({ id: "1", authorId: "2", authorHandle: "test", text });

function fixture(): ModelWeights {
	return {
		version: 1,
		vocabHashBuckets: 3,
		ngramConfig: { charMin: 3, charMax: 5, wordMin: 1, wordMax: 2 },
		structuralFeatureNames: ["rageHook"],
		layer1: { weights: [1, 1, 1, 0, 0, 0, 0, 4], scales: [0.5, 0.25], bias: [-4, -0.5] },
		layer2: {
			weights: [1, 0, 0, 0, 0, 8, 0, 0, 0, 0],
			scales: [1, 1, 2, 1, 1],
			bias: [2, 0, 0, 0, 0],
		},
		classThresholds: {
			clean: 0.5,
			ai_slop: 0.95,
			ragebait: 0.99,
			engagement_farm: 0.95,
			spam_bot: 0.95,
		},
	};
}

test("UTF-8 FNV sparse projection agrees with reference, including surrogate pairs and NFKC", () => {
	expect([...projectNgrams(post("Ａé 🧵!"), 101)].sort((a, b) => a - b)).toEqual([
		7, 13, 18, 31, 53, 61,
	]);
	expect([...projectNgrams(post("a b"), 101)].sort((a, b) => a - b)).toEqual([43, 80, 84, 88]);
});

test("scaled row-major layers, ReLU, softmax and class thresholds", () => {
	const w = fixture();
	const predict = compileLocalModel(w);
	expect(predict(post("a quiet ride")).label).toBe("clean");
	const prediction = predict(post("Only an idiot would"));
	expect(prediction.label).toBe("ragebait");
	// Hidden units [0, 0.5], logits [2, 0, 8, 0, 0].
	expect(prediction.confidence).toBeCloseTo(Math.exp(8) / (Math.exp(8) + Math.exp(2) + 3), 10);
	expect(prediction.accepted).toBe(true);
	w.classThresholds.ragebait = 0.9999;
	expect(compileLocalModel(w)(post("Only an idiot would")).accepted).toBe(false);
	expect(CLASSES.reduce((n, c) => n + prediction.probabilities[c], 0)).toBeCloseTo(1, 12);
});

test("active lexical buckets feed the hidden layer once per bucket", () => {
	const w = fixture();
	w.vocabHashBuckets = 1;
	w.layer1 = { weights: [2, 0], scales: [1], bias: [0] };
	w.layer2 = { weights: [0, 5, 0, 0, 0], scales: [1, 1, 1, 1, 1], bias: [3, 0, 0, 0, 0] };
	const predict = compileLocalModel(w);
	expect(predict(post("")).label).toBe("clean");
	expect(predict(post("one")).label).toBe("ai_slop");
	expect(predict(post("one")).probabilities).toEqual(predict(post("one one one")).probabilities);
});

test("invalid tensor dimensions and out-of-int8 weights fail on compile", () => {
	const w = fixture();
	w.layer1.weights[1] = 128;
	expect(() => compileLocalModel(w)).toThrow();
	w.layer1.weights = [];
	expect(() => compileLocalModel(w)).toThrow();
});

test("structural features handle missing data and distinguish blue replies from ordinary posts", () => {
	const p = { ...post("WOW!!"), likes: 8, replies: 2 };
	const a = {
		id: "2",
		handle: "test",
		seenAt: 0,
		blueVerified: true,
		followers: 20,
		following: 80,
	};
	expect(extractStructuralFeatures(p, a)).toMatchObject({
		capsRatio: 1,
		blueReplyEngagementShare: 0,
		followerShare: 0.2,
	});
	expect(extractStructuralFeatures({ ...p, inReplyToId: "5" }, a).blueReplyEngagementShare).toBe(
		0.2,
	);
	expect(Object.values(extractStructuralFeatures(post(""))).every((x) => Number.isFinite(x))).toBe(
		true,
	);
});

test("personal head transfers votes between similar posts and reversing or clearing restores odds", () => {
	const predict = compileLocalModel(fixture());
	const p = post("COMMENT YES AND REPOST!");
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

test("packaged model loads and returns finite normalized probabilities", () => {
	const result = inferLocalModel(post("I took my bike to the library this morning."));
	expect(CLASSES).toContain(result.label);
	expect(Object.values(result.probabilities).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
});
