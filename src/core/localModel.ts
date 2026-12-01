// On-device Clearfeed v1 distilled int8 classifier (`clearfeed-fnv1a-utf8-v1`).
// Exact parity with ml/verify_inference.py; zero external dependencies or network I/O.
import bundledWeights from "./modelWeights.json";
import type { Account, Post } from "./types";

export const CLASSES = ["clean", "ai_slop", "ragebait", "engagement_farm", "spam_bot"] as const;
export type ModelClass = (typeof CLASSES)[number];
type ClassValues = Record<ModelClass, number>;

export const FEATURE_VERSION = "clearfeed-fnv1a-utf8-v1";
export const STRUCTURAL_FEATURES = [
	"log1p_char_len",
	"uppercase_ratio",
	"exclamation_count",
	"question_count",
	"emoji_count",
	"hashtag_count",
	"mention_count",
	"has_thread_cue",
	"has_dm_cta",
	"has_ai_opener",
	"line_break_density",
	"is_reply",
	"has_link",
	"log1p_followers",
	"follow_ratio",
	"blue_verified",
] as const;
type Feature = (typeof STRUCTURAL_FEATURES)[number];

/** Normalization scales matching ml/train_distill.py input_scale for bounded personal taste votes. */
const TASTE_SCALE = [5, 1, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 8, 1, 1] as const;

export interface QuantizedLayer {
	shape: [number, number];
	scale: number;
	weights_b64: string;
	bias: number[];
}

export interface ModelWeights {
	version: 1;
	feature_version: string;
	hash_buckets: number;
	structural_features: string[];
	labels: string[];
	thresholds: (number | null)[];
	layer1: QuantizedLayer;
	layer2: QuantizedLayer;
}

export interface FeatureInput {
	text: string;
	is_reply?: boolean;
	has_link?: boolean;
	followers?: number;
	following?: number;
	blue_verified?: boolean;
}

export type SparseEntry = readonly [index: number, value: number];

const encoder = new TextEncoder();
const FNV_OFFSET = 2166136261;
const SPACE = /[\t\n\v\f\r \u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+/g;
const WORD_RE = /[\p{L}\p{M}\p{N}_]+/gu;
const LETTER_RE = /^\p{L}$/u;
const UPPER_RE = /^\p{Lu}$/u;
const THREAD_RE = /🧵|(?:^|[^a-z0-9_])(?:thread|1\/\d+)(?:$|[^a-z0-9_])/;
const DM_CTA_RE =
	/\b(?:dms? (?:me|open|for)|(?:i(?:'ll| will)|we(?:'ll| will)) dm|(?:comment|reply|drop|type) [^\n]{0,55}(?:dm|inbox))\b/;
const AI_OPENER_RE =
	/^(?:great (?:post|insight|point|perspective|question)|this resonates|it(?:'s| is) (?:truly |absolutely )?fascinating|indeed|well said|absolutely)(?:$|[^a-z0-9_])/;
const HASHTAG_RE = /#[a-z0-9_]/g;
const MENTION_RE = /@[a-z0-9_]/g;
const LINK_RE = /\bhttps?:\/\/|\bt\.co\//i;

export function fnv1a(text: string): number {
	let hash = FNV_OFFSET;
	for (const byte of encoder.encode(text)) {
		hash = Math.imul(hash ^ byte, 16777619) >>> 0;
	}
	return hash;
}

function countEmoji(chars: string[]): number {
	let bases = 0;
	let regional = 0;
	for (const char of chars) {
		const code = char.codePointAt(0)!;
		if (code >= 0x1f1e6 && code <= 0x1f1ff) {
			regional += 1;
		} else {
			bases += (regional + 1) >> 1;
			regional = 0;
			if (
				(code >= 0x2600 && code <= 0x27bf) ||
				(code >= 0x1f300 && code <= 0x1faff && !(code >= 0x1f3fb && code <= 0x1f3ff))
			) {
				bases += 1;
			}
		}
	}
	return bases + ((regional + 1) >> 1);
}

function toFeatureInput(post: Post, account?: Account): FeatureInput {
	return {
		text: post.text,
		is_reply: Boolean(post.inReplyToId),
		has_link: LINK_RE.test(post.text),
		followers: account?.followers ?? 0,
		following: account?.following ?? 0,
		blue_verified: Boolean(account?.blueVerified),
	};
}

export function extractStructuralFeatures(post: Post, account?: Account): Record<Feature, number> {
	const input = toFeatureInput(post, account);
	const values = computeStructuralValues(input);
	return Object.fromEntries(STRUCTURAL_FEATURES.map((name, i) => [name, values[i]!])) as Record<
		Feature,
		number
	>;
}

function computeStructuralValues(
	input: FeatureInput,
	precomputed?: { text: string; chars: string[]; lower: string; canonical: string },
): number[] {
	const text = precomputed?.text ?? input.text.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
	const chars = precomputed?.chars ?? Array.from(text);
	const lower = precomputed?.lower ?? chars.map((ch) => ch.toLowerCase()).join("");
	const canonical = precomputed?.canonical ?? lower.replace(SPACE, " ").replace(/^ +| +$/g, "");
	let letters = 0;
	let upper = 0;
	let exclamations = 0;
	let questions = 0;
	let newlines = 0;
	for (const ch of chars) {
		if (ch === "!") exclamations += 1;
		else if (ch === "?") questions += 1;
		else if (ch === "\n") newlines += 1;
		else if (LETTER_RE.test(ch)) {
			letters += 1;
			if (UPPER_RE.test(ch)) upper += 1;
		}
	}
	const followers = Math.max(0, input.followers ?? 0);
	const following = Math.max(0, input.following ?? 0);
	return [
		Math.log1p(chars.length),
		upper / Math.max(1, letters),
		exclamations,
		questions,
		countEmoji(chars),
		lower.match(HASHTAG_RE)?.length ?? 0,
		lower.match(MENTION_RE)?.length ?? 0,
		THREAD_RE.test(lower) ? 1 : 0,
		DM_CTA_RE.test(lower) ? 1 : 0,
		AI_OPENER_RE.test(canonical) ? 1 : 0,
		newlines / Math.max(1, chars.length),
		input.is_reply ? 1 : 0,
		input.has_link ? 1 : 0,
		Math.log1p(followers),
		following / Math.max(1, followers + following),
		input.blue_verified ? 1 : 0,
	];
}

/** Exact sparse feature extractor matching ml/verify_inference.py (signed FNV-1a + 16 structural). */
export function extractSparseFeatures(input: FeatureInput, buckets = 2048): SparseEntry[] {
	const text = input.text.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
	const chars = Array.from(text);
	// Per-code-point lowercase avoids contextual final-sigma differences vs Python char.lower().
	const lower = chars.map((ch) => ch.toLowerCase()).join("");
	const canonical = lower.replace(SPACE, " ").replace(/^ +| +$/g, "");
	const tokens = canonical.match(WORD_RE) ?? [];
	const counts = new Map<number, number>();
	const mask = buckets - 1;

	const add = (token: string) => {
		const hashed = fnv1a(token);
		const bucket = hashed & mask;
		const sign = (hashed & 0x80000000) !== 0 ? -1 : 1;
		counts.set(bucket, (counts.get(bucket) ?? 0) + sign);
	};

	for (const token of tokens) add(`w:${token}`);
	for (let i = 0; i + 1 < tokens.length; i++) add(`w2:${tokens[i]} ${tokens[i + 1]}`);
	const paddedChars = Array.from(`^${canonical}$`);
	for (const width of [3, 4, 5] as const) {
		for (let start = 0; start + width <= paddedChars.length; start++) {
			add(`c:${paddedChars.slice(start, start + width).join("")}`);
		}
	}

	let sumSq = 0;
	for (const value of counts.values()) sumSq += value * value;
	const norm = Math.sqrt(sumSq) || 1;
	const sortedBuckets = [...counts.keys()].sort((a, b) => a - b);
	const sparse: SparseEntry[] = [];
	for (const index of sortedBuckets) {
		const count = counts.get(index)!;
		if (count !== 0) sparse.push([index, Math.fround(count / norm)]);
	}

	const structural = computeStructuralValues(input, { text, chars, lower, canonical });
	for (let i = 0; i < structural.length; i++) {
		const val = structural[i]!;
		if (val) sparse.push([buckets + i, Math.fround(val)]);
	}
	return sparse;
}

export interface Prediction {
	label: ModelClass;
	confidence: number;
	accepted: boolean;
	probabilities: ClassValues;
}

function decodeInt8Base64(b64: string, expectedLength: number): Int8Array {
	const raw = atob(b64);
	if (raw.length !== expectedLength) {
		throw new Error(`Invalid quantized tensor byte length: ${raw.length} !== ${expectedLength}`);
	}
	const out = new Int8Array(expectedLength);
	for (let i = 0; i < expectedLength; i++) {
		const byte = raw.charCodeAt(i);
		out[i] = byte >= 128 ? byte - 256 : byte;
	}
	return out;
}

function validateLayer(layer: QuantizedLayer, rows: number, cols: number): Int8Array {
	if (
		!Array.isArray(layer.shape) ||
		layer.shape[0] !== rows ||
		layer.shape[1] !== cols ||
		!Number.isFinite(layer.scale) ||
		layer.scale <= 0 ||
		!Array.isArray(layer.bias) ||
		layer.bias.length !== rows ||
		!layer.bias.every(Number.isFinite)
	) {
		throw new Error("Invalid quantized layer metadata");
	}
	return decodeInt8Base64(layer.weights_b64, rows * cols);
}

export function compileLocalModelRuntime(weights: ModelWeights) {
	const buckets = weights.hash_buckets;
	const features = weights.structural_features;
	if (
		weights.version !== 1 ||
		weights.feature_version !== FEATURE_VERSION ||
		!Number.isSafeInteger(buckets) ||
		buckets < 1 ||
		(buckets & (buckets - 1)) !== 0 ||
		features.length !== STRUCTURAL_FEATURES.length ||
		!STRUCTURAL_FEATURES.every((f, i) => features[i] === f) ||
		weights.labels.length !== CLASSES.length ||
		!CLASSES.every((c, i) => weights.labels[i] === c) ||
		weights.thresholds.length !== CLASSES.length ||
		weights.thresholds[0] !== null ||
		weights.thresholds
			.slice(1)
			.some((t) => typeof t !== "number" || !Number.isFinite(t) || t < 0 || t > 1)
	) {
		throw new Error("Unsupported Clearfeed local model contract");
	}

	const inputs = buckets + features.length;
	const hiddenSize = weights.layer1.shape[0];
	if (!Number.isSafeInteger(hiddenSize) || hiddenSize < 1) {
		throw new Error("Invalid hidden layer size");
	}
	const l1Raw = validateLayer(weights.layer1, hiddenSize, inputs);
	const l2Raw = validateLayer(weights.layer2, CLASSES.length, hiddenSize);
	const l1Scale = weights.layer1.scale;
	const l1Bias = weights.layer1.bias;
	const l2Scale = weights.layer2.scale;
	const l2Bias = weights.layer2.bias;
	const thresholds = weights.thresholds;

	// Compute probabilities from pre-extracted sparse features matching verify_inference.py bit-for-bit.
	const forwardSparse = (sparse: SparseEntry[], tasteAdjustment = 0): number[] => {
		const hidden = new Float64Array(hiddenSize);
		for (let h = 0; h < hiddenSize; h++) {
			const rowOffset = h * inputs;
			let acc = 0;
			for (let k = 0; k < sparse.length; k++) {
				const [index, value] = sparse[k]!;
				acc += value * l1Raw[rowOffset + index]!;
			}
			const activated = acc * l1Scale + l1Bias[h]!;
			hidden[h] = activated > 0 ? activated : 0;
		}
		const logits = new Array<number>(CLASSES.length);
		for (let c = 0; c < CLASSES.length; c++) {
			const rowOffset = c * hiddenSize;
			let acc = 0;
			for (let h = 0; h < hiddenSize; h++) acc += hidden[h]! * l2Raw[rowOffset + h]!;
			logits[c] = acc * l2Scale + l2Bias[c]!;
		}
		if (tasteAdjustment !== 0) {
			logits[0] = logits[0]! + Math.max(-0.75, Math.min(0.75, tasteAdjustment));
		}
		let peak = logits[0]!;
		for (let c = 1; c < logits.length; c++) {
			if (logits[c]! > peak) peak = logits[c]!;
		}
		const exps = logits.map((x) => Math.exp(x - peak));
		let total = 0;
		for (const e of exps) total += e;
		return exps.map((e) => e / total);
	};

	const route = (probs: number[]): number => {
		let winner = 0;
		for (let i = 1; i < CLASSES.length; i++) {
			const threshold = thresholds[i]!;
			if (threshold < 1 && probs[i]! >= threshold && (winner === 0 || probs[i]! > probs[winner]!)) {
				winner = i;
			}
		}
		return winner;
	};

	const predictInput = (input: FeatureInput, personalWeights: PersonalWeights = {}): Prediction => {
		const sparse = extractSparseFeatures(input, buckets);
		let taste = 0;
		if (personalWeights.coefficients?.length === STRUCTURAL_FEATURES.length) {
			for (let k = sparse.length - 1; k >= 0; k--) {
				const [index, value] = sparse[k]!;
				if (index < buckets) break;
				const featIdx = index - buckets;
				taste += (personalWeights.coefficients[featIdx] ?? 0) * (value / TASTE_SCALE[featIdx]!);
			}
		}
		const probs = forwardSparse(sparse, taste);
		const winner = route(probs);
		const label = CLASSES[winner]!;
		const probabilities = Object.fromEntries(CLASSES.map((c, i) => [c, probs[i]!])) as ClassValues;
		return {
			label,
			confidence: probs[winner]!,
			accepted: winner !== 0,
			probabilities,
		};
	};

	const predictPost = (
		post: Post,
		account?: Account,
		personalWeights: PersonalWeights = {},
		_now = Date.now(),
	): Prediction => predictInput(toFeatureInput(post, account), personalWeights);

	return { predictPost, predictInput, forwardSparse, route };
}

export function compileLocalModel(weights: ModelWeights) {
	return compileLocalModelRuntime(weights).predictPost;
}

export const bundledModelRuntime = compileLocalModelRuntime(
	bundledWeights as unknown as ModelWeights,
);
export const inferLocalModel = bundledModelRuntime.predictPost;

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
		const vector = STRUCTURAL_FEATURES.map((f, i) => structural[f] / TASTE_SCALE[i]!);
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
