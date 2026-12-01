// The training/export contract, including hashing examples, lives in docs/model-contract.md.
import bundledWeights from "./modelWeights.json";
import type { Account, Post } from "./types";

export const CLASSES = ["clean", "ai_slop", "ragebait", "engagement_farm", "spam_bot"] as const;
export type ModelClass = (typeof CLASSES)[number];
type ClassValues = Record<ModelClass, number>;

export const STRUCTURAL_FEATURES = [
	"capsRatio",
	"exclamationDensity",
	"questionDensity",
	"threadHook",
	"emojiDensity",
	"aiHook",
	"rageHook",
	"engagementHook",
	"repostHook",
	"quoteDunk",
	"spamHook",
	"followerShare",
	"accountAgeYears",
	"isReply",
	"blueReplyEngagementShare",
] as const;
type Feature = (typeof STRUCTURAL_FEATURES)[number];
export interface QuantizedLayer {
	/** Output-major signed int8 values, contiguous input columns for each output. */
	weights: number[];
	/** One positive dequantization scale and one float bias per output. */
	scales: number[];
	bias: number[];
}
export interface ModelWeights {
	version: 1;
	vocabHashBuckets: number;
	ngramConfig: { charMin: 3; charMax: 5; wordMin: 1; wordMax: 2 };
	structuralFeatureNames: Feature[];
	layer1: QuantizedLayer;
	layer2: QuantizedLayer;
	classThresholds: ClassValues;
}

const boundedText = (post: Post) => post.text.slice(0, 512);
export function extractStructuralFeatures(
	post: Post,
	account?: Account,
	now = Date.now(),
): Record<Feature, number> {
	const text = boundedText(post);
	const length = Math.max(text.length, 1);
	const letters = text.match(/[a-z]/gi)?.length ?? 0;
	const reply = Boolean(post.inReplyToId);
	const likes = post.likes ?? 0;
	const replies = post.replies ?? 0;
	return {
		capsRatio: (text.match(/[A-Z]/g)?.length ?? 0) / Math.max(1, letters),
		exclamationDensity: Math.min(1, (20 * (text.match(/!/g)?.length ?? 0)) / length),
		questionDensity: Math.min(1, (20 * (text.match(/\?/g)?.length ?? 0)) / length),
		threadHook: Number(/(?:^|\s)(?:a thread\b|1\/\d+\b)|🧵/i.test(text)),
		emojiDensity: Math.min(
			1,
			(8 * (text.match(/\p{Extended_Pictographic}/gu)?.length ?? 0)) / length,
		),
		aiHook: Number(
			/\b(?:delve into|in today's (?:fast-paced|ever-evolving)|a testament to)\b/i.test(text),
		),
		rageHook: Number(/\b(?:only an idiot would|these idiots|you morons)\b/i.test(text)),
		engagementHook: Number(/\b(?:reply|comment)\s+["'“‘]?(?:yes|agree|amen)\b/i.test(text)),
		repostHook: Number(/\b(?:like and (?:repost|retweet)|repost if you agree)\b/i.test(text)),
		quoteDunk: Number(
			Boolean(post.quotedId) && /\b(?:imagine|clown|idiot|moron|pathetic)\w*\b/i.test(text),
		),
		spamHook: Number(/\b(?:claim (?:your|free) airdrop|double your crypto)\b/i.test(text)),
		followerShare:
			account?.followers !== undefined && account.following !== undefined
				? account.followers / Math.max(1, account.followers + account.following)
				: 0,
		accountAgeYears: account?.createdAt
			? Math.max(0, Math.min(1, (now - account.createdAt) / (365.25 * 86400000 * 5)))
			: 0,
		isReply: Number(reply),
		blueReplyEngagementShare:
			account?.blueVerified && reply ? replies / Math.max(1, likes + replies) : 0,
	};
}

const encoder = new TextEncoder();
const FNV = 2166136261;
const step = (hash: number, byte: number) => Math.imul(hash ^ byte, 16777619) >>> 0;
const charSeed = step(step(FNV, 99), 58);
const wordSeed = step(step(FNV, 119), 58);

function hashWord(hash: number, word: string): number {
	for (const byte of encoder.encode(word)) hash = step(hash, byte);
	return hash;
}

/** Binary bucket presence; char lengths count Unicode code points, FNV hashes UTF-8 bytes. */
export function projectNgrams(post: Post, buckets: number): Set<number> {
	const text = boundedText(post).normalize("NFKC").toLowerCase();
	const bytes = encoder.encode(text);
	const active = new Set<number>();
	for (let start = 0; start < bytes.length; start++) {
		if ((bytes[start]! & 192) === 128) continue;
		let hash = charSeed;
		let end = start;
		for (let chars = 1; chars <= 5 && end < bytes.length; chars++) {
			do {
				hash = step(hash, bytes[end++]!);
			} while (end < bytes.length && (bytes[end]! & 192) === 128);
			if (chars >= 3) active.add(hash % buckets);
		}
	}
	let prev: number | undefined;
	for (const word of text.match(/[\p{L}\p{N}_]+/gu) ?? []) {
		const current = hashWord(wordSeed, word);
		active.add(current % buckets);
		if (prev !== undefined) active.add(hashWord(step(prev, 32), word) % buckets);
		prev = current;
	}
	return active;
}

export interface Prediction {
	label: ModelClass;
	confidence: number;
	accepted: boolean;
	probabilities: ClassValues;
}

function validateLayer(layer: QuantizedLayer, inputs: number, outputs: number): void {
	if (
		layer.weights.length !== inputs * outputs ||
		layer.bias.length !== outputs ||
		layer.scales.length !== outputs ||
		!layer.bias.every(Number.isFinite) ||
		!layer.scales.every((s) => Number.isFinite(s) && s > 0) ||
		!layer.weights.every((q) => Number.isInteger(q) && q >= -128 && q <= 127)
	) {
		throw new Error("Invalid quantized layer dimensions or values");
	}
}

export function compileLocalModel(weights: ModelWeights) {
	const {
		vocabHashBuckets: buckets,
		structuralFeatureNames: features,
		layer1,
		layer2,
		ngramConfig: cfg,
	} = weights;
	const inputs = buckets + features.length;
	const hiddenSize = layer1.bias.length;
	if (
		weights.version !== 1 ||
		!Number.isSafeInteger(buckets) ||
		buckets < 1 ||
		!hiddenSize ||
		cfg.charMin !== 3 ||
		cfg.charMax !== 5 ||
		cfg.wordMin !== 1 ||
		cfg.wordMax !== 2 ||
		new Set(features).size !== features.length ||
		!features.every((f) => STRUCTURAL_FEATURES.includes(f)) ||
		!CLASSES.every(
			(c) =>
				Number.isFinite(weights.classThresholds[c]) &&
				weights.classThresholds[c] >= 0 &&
				weights.classThresholds[c] <= 1,
		)
	) {
		throw new Error("Unsupported local model contract");
	}
	validateLayer(layer1, inputs, hiddenSize);
	validateLayer(layer2, hiddenSize, CLASSES.length);
	// Transpose once. Each active input now adds one contiguous row of int8 weights.
	const rows = new Int8Array(inputs * hiddenSize);
	for (let h = 0; h < hiddenSize; h++) {
		for (let i = 0; i < inputs; i++) rows[i * hiddenSize + h] = layer1.weights[h * inputs + i]!;
	}
	const output = Int8Array.from(layer2.weights);
	return (
		post: Post,
		account?: Account,
		personalWeights: PersonalWeights = {},
		now = Date.now(),
	): Prediction => {
		const structural = extractStructuralFeatures(post, account, now);
		const hidden = new Float64Array(hiddenSize);
		const add = (index: number, value: number) => {
			const offset = index * hiddenSize;
			for (let h = 0; h < hiddenSize; h++) hidden[h] = hidden[h]! + rows[offset + h]! * value;
		};
		for (const i of projectNgrams(post, buckets)) add(i, 1);
		for (let i = 0; i < features.length; i++) {
			const value = structural[features[i]!];
			if (value) add(buckets + i, value);
		}
		for (let h = 0; h < hiddenSize; h++)
			hidden[h] = Math.max(0, hidden[h]! * layer1.scales[h]! + layer1.bias[h]!);
		const logits = CLASSES.map((_, c) => {
			let sum = 0;
			for (let h = 0; h < hiddenSize; h++) sum += output[c * hiddenSize + h]! * hidden[h]!;
			return sum * layer2.scales[c]! + layer2.bias[c]!;
		});
		// A bounded binary head adjusts clean odds for posts similar to voted-on examples.
		let taste = 0;
		for (const [i, feature] of STRUCTURAL_FEATURES.entries())
			taste += (personalWeights.coefficients?.[i] ?? 0) * structural[feature];
		logits[0] = logits[0]! + Math.max(-0.75, Math.min(0.75, taste));
		const peak = Math.max(...logits);
		const label = CLASSES[logits.indexOf(peak)]!;
		const exps = logits.map((x) => Math.exp(x - peak));
		const total = exps.reduce((a, b) => a + b, 0);
		const probabilities = Object.fromEntries(
			CLASSES.map((c, i) => [c, exps[i]! / total]),
		) as ClassValues;
		return {
			label,
			confidence: probabilities[label],
			accepted: probabilities[label] >= weights.classThresholds[label],
			probabilities,
		};
	};
}

export const inferLocalModel = compileLocalModel(bundledWeights as ModelWeights);

export const TASTE_KEY = "clearfeed_taste_v1";
interface TasteVote {
	handle: string;
	vector: number[];
}
export interface PersonalWeights {
	votes?: TasteVote[];
	coefficients?: number[];
}

const MAX_VOTES = 64;
function combineVotes(votes: TasteVote[]): PersonalWeights {
	const coefficients = STRUCTURAL_FEATURES.map((_, i) =>
		votes.reduce((sum, v) => sum + v.vector[i]!, 0),
	);
	return { votes, coefficients };
}

export function sanitizePersonalWeights(raw: unknown): PersonalWeights {
	if (!raw || typeof raw !== "object" || !("votes" in raw) || !Array.isArray(raw.votes)) return {};
	const votes: TasteVote[] = [];
	for (const v of raw.votes.slice(-MAX_VOTES)) {
		if (
			v &&
			typeof v.handle === "string" &&
			/^\w{1,20}$/.test(v.handle) &&
			Array.isArray(v.vector) &&
			v.vector.length === STRUCTURAL_FEATURES.length &&
			v.vector.every(
				(x: unknown) => typeof x === "number" && Number.isFinite(x) && Math.abs(x) <= 0.25,
			)
		)
			votes.push({ handle: v.handle, vector: v.vector });
	}
	return combineVotes(votes);
}

export async function loadPersonalWeights(): Promise<PersonalWeights> {
	try {
		return sanitizePersonalWeights((await chrome.storage.local.get(TASTE_KEY))[TASTE_KEY]);
	} catch {
		return {};
	}
}

/** Replacing/removing a vote retracts that account's previous contribution. */
export function withTasteVote(
	current: PersonalWeights,
	handle: string,
	post: Post,
	account: Account | undefined,
	vote: "fine" | "spam" | null,
): PersonalWeights {
	const votes = (current.votes ?? []).filter((v) => v.handle !== handle);
	if (vote) {
		const structural = extractStructuralFeatures(post, account);
		const vector = STRUCTURAL_FEATURES.map((f) => structural[f]);
		const length = Math.max(1, Math.hypot(...vector));
		votes.push({
			handle,
			vector: vector.map((v) => ((vote === "fine" ? 0.25 : -0.25) * v) / length),
		});
	}
	return combineVotes(votes.slice(-MAX_VOTES));
}

let pendingTaste: Promise<PersonalWeights> = Promise.resolve({});
function persistTaste(
	update: (current: PersonalWeights) => PersonalWeights,
): Promise<PersonalWeights> {
	const write = async () => {
		try {
			const stored = await chrome.storage.local.get(TASTE_KEY);
			const next = update(sanitizePersonalWeights(stored[TASTE_KEY]));
			await chrome.storage.local.set({ [TASTE_KEY]: next });
			return next;
		} catch {
			return loadPersonalWeights();
		}
	};
	pendingTaste = pendingTaste
		.catch(() => ({}))
		.then(() =>
			globalThis.navigator?.locks ? navigator.locks.request(TASTE_KEY, write) : write(),
		);
	return pendingTaste;
}

export function setTasteVote(
	handle: string,
	post: Post,
	account: Account | undefined,
	vote: "fine" | "spam" | null,
): Promise<PersonalWeights> {
	return persistTaste((current) => withTasteVote(current, handle, post, account, vote));
}

/** Undo even when the previous vote was made on a different post by this account. */
export function restoreTasteVote(
	handle: string,
	previous: PersonalWeights,
): Promise<PersonalWeights> {
	return persistTaste((current) => {
		const prior = previous.votes?.find((v) => v.handle === handle);
		const votes = (current.votes ?? []).filter((v) => v.handle !== handle);
		if (prior) votes.push(prior);
		return combineVotes(votes.slice(-MAX_VOTES));
	});
}
