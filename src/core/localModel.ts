// On-device Clearfeed Mini-Jev v2. The dependency-free oracle is ml/v2/verify_inference.py.
import bundledWeights from "./modelWeights.json";
import type { Account, Post } from "./types";

export const CLASSES = [
	"clean",
	"ai_slop",
	"ragebait",
	"engagement_farm",
	"spam_bot",
	"phishing_scam",
] as const;
export type ModelClass = (typeof CLASSES)[number];
type ClassValues = Record<Exclude<ModelClass, "phishing_scam">, number> & {
	phishing_scam?: number;
};
export const HEADS = [
	"phishing_scam",
	"spam_bot",
	"ai_slop",
	"engagement_bait",
	"ragebait",
] as const;
export type Head = (typeof HEADS)[number];
const PRIMARY_LABELS = [
	"phishing_scam",
	"spam_bot",
	"ai_slop",
	"engagement_farm",
	"ragebait",
] as const;

export const FEATURE_VERSION = "clearfeed-minijev-v2";
const HASH_BUCKETS = 4096;
const HIDDEN_SIZE = 128;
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
	"has_shortener_url",
	"has_suspicious_host",
	"has_phish_lure",
	"has_crypto_scam_cta",
	"has_support_impersonation_lure",
	"url_count",
	"url_path_entropy",
	"handle_bot_pattern",
	"op_name_impersonation",
	"parent_echo_ratio",
] as const;
type Feature = (typeof STRUCTURAL_FEATURES)[number];

/** Normalization scales matching ml/train_distill.py input_scale for bounded personal taste votes. */
const TASTE_SCALE = [5, 1, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 8, 1, 1] as const;
// Preserve the stored v1 vote format and keep scam scores outside the taste adjustment.
const TASTE_FEATURES = STRUCTURAL_FEATURES.slice(0, TASTE_SCALE.length);

export interface QuantizedLayer {
	shape: [number, number];
	scale: number;
	weights_b64: string;
	bias: number[];
}

type TreeNode = number | [feature: number, cutoff: number, left: number, right: number];
type Tree = TreeNode[];

export interface ModelWeights {
	version: 2;
	weight_bits: 7;
	feature_version: string;
	hash_buckets: number;
	structural_features: string[];
	labels: string[];
	thresholds: number[];
	temperatures: number[];
	trees: Tree[][];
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
	author_handle?: string;
	author_display_name?: string;
	parent_text?: string;
	parent_echo?: number;
	op_handle?: string;
	op_display_name?: string;
	urls?: string[];
}

export interface ModelContext {
	authorHandle?: string;
	authorDisplayName?: string;
	parentText?: string;
	parentEcho?: number;
	opHandle?: string;
	opDisplayName?: string;
	urls?: string[];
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
const LINK_RE = /\b(?:https?:\/\/[^\t\n\v\f\r <>"']+|t\.co\/[^\t\n\v\f\r <>"']+)/gi;
const URL_PARTS = /^(?:https?:\/\/)?([^/?#\t\n\v\f\r ]+)([^\t\n\v\f\r ]*)$/i;
const SHORTENERS = new Set(
	"t.co bit.ly tinyurl.com cutt.ly rb.gy is.gd rebrand.ly shorturl.at ow.ly buff.ly lnkd.in bitly.com t.ly goo.gl".split(
		" ",
	),
);
const CLOUDFLARE_HOST = /(?:^|\.)(?:pages|workers)\.dev$/;
const FREE_HOSTS =
	"vercel.app netlify.app web.app firebaseapp.com github.io wixsite.com weebly.com blogspot.com carrd.co duckdns.org glitch.me ngrok-free.app sites.google.com cloudfront.net".split(
		" ",
	);
const HOST_CUE =
	/(?:^|[.-])(?:secure|verify|verification|login|auth|wallet|claim|airdrop|restore|recover|recovery|support|reward|bonus|connect|signin|update)(?:$|[.-])/;
const IP_HOST = /^\d{1,3}(?:\.\d{1,3}){3}$/;
const DOCUMENTATION_IP = ["192.0.2.", "198.51.100.", "203.0.113."];
const PHISH_LURE =
	/\b(?:(?:claim|redeem|activate) (?:your |the )?(?:airdrop|bonus|reward|allocation|refund|tokens?|now)|(?:verify|validate|revalidate|restore|unlock|secure|suspend|reactivate|sync|rectify) (?:your |the )?(?:identity|profile|account|wallet|access|payment)|(?:confirm|update) (?:your |the )?(?:billing|payment|login|password|credentials)|(?:sign|log) in to (?:continue|verify|claim)|(?:account|wallet) (?:has been |was |is |will be )?(?:locked|suspended|limited|flagged|restricted))\b/;
const PHISH_FLOW =
	/\b(?:(?:unlock|restore|reactivate|resync|revalidate|validate|verify|confirm) (?:your |the )?(?:wallet signature|account status|login session|payment method|access)|(?:reactivate|restore) (?:before|to continue)|(?:authenticate|verify|validate) (?:again |now )?(?:at|via|through|using)|(?:sign in|log in|enter) (?:using|via|through) (?:your |the |our )?(?:secure|verification|resolution|recovery) (?:form|page|portal|link)|(?:wallets?|assets?) [^.\n]{0,35}(?:must|need to) (?:link|migrate|reconnect))\b/;
const CRYPTO_CTA =
	/\b(?:connect (?:your |the )?wallet|sign (?:the |a |this )?transaction|(?:approve|revoke) (?:your |the )?(?:wallet|token|permission)|seed phrase|recovery phrase|private key|(?:claim|redeem) (?:your |the )?(?:airdrop|allocation|tokens?)|airdrop (?:is live|ends|eligibility)|(?:wallet|crypto) (?:validation|rectification))\b/;
const CRYPTO_FLOW =
	/\b(?:(?:import|link|pair|reconnect|resync|migrate) (?:your |the )?(?:wallet|address|assets)|(?:enter|paste|provide|send|share) (?:your |the )?(?:12 words|24 words|twelve words|recovery code|wallet key)|(?:confirm|authorize|sign) (?:your |the |this )?(?:wallet signature|spend approval|migration|permit)|(?:lock|unlock|claim) (?:your |the )?(?:token balance|wallet balance|allocation|distribution)|wallet (?:sync|migration|signature|revalidation) (?:issue|failed|required|link))\b/;
const SUPPORT_LURE =
	/\b(?:(?:dm|message|contact|inbox|reach out to) (?:me|us|our (?:team|agent)|support|@\w+)|(?:official|customer|live|wallet|technical) support|(?:support|recovery) (?:desk|team|agent|specialist|service|ticket)|(?:recover|restore) (?:your |lost )?(?:funds|crypto|wallet|account)|(?:send|share) (?:your |the )?(?:seed|phrase|otp|ticket|case id))\b/;
const SUPPORT_FLOW =
	/\b(?:(?:my|our) (?:only |official )?(?:backup|helpdesk|help desk) (?:account|profile|handle)|(?:my|our) official backup|(?:verification|recovery|resolution) (?:portal|form)|(?:get|send) (?:your |the )?(?:funds|crypto) back|(?:immediate|urgent) (?:account|wallet) (?:recovery|help)|(?:account|wallet) recovery (?:team|agent|specialist|desk|ticket|link|portal)|contact me from this account)\b/;
const BOT_HANDLE =
	/(?:\d{4,}$|(?:^|_)\w{1,6}_\d{2,}$|(?:^|_)(?:reply|promo|airdrops?|giveaways?|earn|crypto)_?\d*$|(?:bot|promo|airdrop|rewards?)\d{2,}$|(?:^|_)(?:ai|bot|auto|agent|shill|pump|signals?)(?:_|$))/i;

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

function toFeatureInput(post: Post, account?: Account, context?: ModelContext): FeatureInput {
	return {
		text: post.text,
		is_reply: Boolean(post.inReplyToId),
		followers: account?.followers ?? 0,
		following: account?.following ?? 0,
		blue_verified: Boolean(account?.blueVerified),
		author_handle: context?.authorHandle ?? post.authorHandle,
		author_display_name: context?.authorDisplayName ?? account?.displayName,
		parent_text: context?.parentText,
		parent_echo: context?.parentEcho,
		op_handle: context?.opHandle,
		op_display_name: context?.opDisplayName,
		urls: context?.urls ?? post.urls,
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

function parseUrls(text: string, expanded: string[] = []): [string, string][] {
	const visible = text.match(LINK_RE) ?? [];
	const urls = new Map<string, [string, string]>();
	let resolved = 0;
	for (const [index, candidate] of [...expanded, ...visible].entries()) {
		const match = candidate.replace(/[.,!?;:)\]}]+$/, "").match(URL_PARTS);
		if (!match) continue;
		const host = match[1]!.split("@").at(-1)!.split(":", 1)[0]!.toLowerCase().replace(/\.+$/, "");
		const path = match[2]!;
		if (index >= expanded.length && host === "t.co" && resolved > 0) {
			resolved--;
			continue;
		}
		if (index < expanded.length && host !== "t.co") resolved++;
		if (host) urls.set(host + path, [host, path]);
	}
	return [...urls.values()];
}

function suspiciousHost(host: string): boolean {
	return (
		(IP_HOST.test(host) && !DOCUMENTATION_IP.some((prefix) => host.startsWith(prefix))) ||
		host.split(".").some((part) => part.startsWith("xn--")) ||
		CLOUDFLARE_HOST.test(host) ||
		FREE_HOSTS.some((suffix) => host === suffix || host.endsWith(`.${suffix}`)) ||
		HOST_CUE.test(host) ||
		(host.match(/-/g)?.length ?? 0) >= 3
	);
}

function pathEntropy(path: string): number {
	const chars = Array.from(path)
		.slice(0, 256)
		.filter((char) => !"/?#&=".includes(char));
	const counts = new Map<string, number>();
	for (const char of chars) counts.set(char, (counts.get(char) ?? 0) + 1);
	let entropy = 0;
	for (const count of counts.values()) {
		const share = count / chars.length;
		entropy -= share * Math.log2(share);
	}
	return entropy;
}

function impersonatesOp(input: FeatureInput): boolean {
	const author = input.author_handle?.toLowerCase().replace(/^@+/, "");
	const op = input.op_handle?.toLowerCase().replace(/^@+/, "");
	if (!input.is_reply || !author || !op || author === op) return false;
	const name = input.author_display_name?.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "") ?? "";
	const opName = input.op_display_name?.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
	return name === opName && Array.from(name).length >= 3;
}

function parentEcho(text: string, parent?: string): number {
	if (!parent) return 0;
	const tokens = (s: string) =>
		new Set(
			s
				.replace(LINK_RE, " ")
				.replace(/(^|\s)@\w{1,20}/g, " ")
				.toLowerCase()
				.match(WORD_RE) ?? [],
		);
	const child = tokens(text);
	const source = tokens(parent);
	let shared = 0;
	for (const token of child) if (source.has(token)) shared++;
	return shared / Math.max(1, child.size + source.size - shared);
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
	const urls = parseUrls(text, input.urls);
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
		input.has_link || urls.length > 0 ? 1 : 0,
		Math.log1p(followers),
		following / Math.max(1, followers + following),
		input.blue_verified ? 1 : 0,
		urls.some(([host]) => SHORTENERS.has(host)) ? 1 : 0,
		urls.some(([host]) => suspiciousHost(host)) ? 1 : 0,
		PHISH_LURE.test(lower) || PHISH_FLOW.test(lower) ? 1 : 0,
		CRYPTO_CTA.test(lower) || CRYPTO_FLOW.test(lower) ? 1 : 0,
		SUPPORT_LURE.test(lower) || SUPPORT_FLOW.test(lower) ? 1 : 0,
		urls.length,
		Math.max(0, ...urls.map(([, path]) => pathEntropy(path))),
		BOT_HANDLE.test(input.author_handle ?? "") ? 1 : 0,
		impersonatesOp(input) ? 1 : 0,
		input.parent_echo ?? parentEcho(text, input.parent_text),
	];
}

/** Signed FNV-1a and structural values, in ascending index order. */
export function extractSparseFeatures(input: FeatureInput, buckets = HASH_BUCKETS): SparseEntry[] {
	const text = input.text.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
	const chars = Array.from(text);
	// Per-code-point lowercase avoids contextual final-sigma differences vs Python char.lower().
	const lower = chars.map((ch) => ch.toLowerCase()).join("");
	const canonical = lower.replace(SPACE, " ").replace(/^ +| +$/g, "");
	const tokens = canonical.match(WORD_RE) ?? [];
	const counts = new Map<number, number>();
	const mask = buckets - 1;

	const add = (hashed: number) => {
		const bucket = hashed & mask;
		const sign = (hashed & 0x80000000) !== 0 ? -1 : 1;
		counts.set(bucket, (counts.get(bucket) ?? 0) + sign);
	};

	for (const token of tokens) add(fnv1a(`w:${token}`));
	for (let i = 0; i + 1 < tokens.length; i++) add(fnv1a(`w2:${tokens[i]} ${tokens[i + 1]}`));
	const bytes = encoder.encode(`^${canonical}$`);
	const prefix = fnv1a("c:");
	for (let start = 0; start < bytes.length; ) {
		let hash = prefix;
		let end = start;
		for (let width = 1; width <= 5 && end < bytes.length; width++) {
			do {
				hash = Math.imul(hash ^ bytes[end++]!, 16777619);
			} while ((bytes[end]! & 0xc0) === 0x80);
			if (width === 1) start = end;
			if (width >= 3) add(hash);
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
	heads?: Record<Head, number>;
	triggers?: Head[];
}

export interface MultiHeadPrediction extends Prediction {
	heads: Record<Head, number>;
	triggers: Head[];
}

function validateLayer(layer: QuantizedLayer, rows: number, cols: number): Int8Array {
	const raw = atob(layer.weights_b64);
	const size = rows * cols;
	if (
		layer.shape[0] !== rows ||
		layer.shape[1] !== cols ||
		raw.length !== Math.ceil((size * 7) / 8) ||
		!Number.isFinite(layer.scale) ||
		layer.scale <= 0 ||
		layer.bias.length !== rows ||
		!layer.bias.every(Number.isFinite)
	) {
		throw new Error("Invalid packed quantized layer");
	}
	const out = new Int8Array(size);
	let pending = 0;
	let bits = 0;
	let offset = 0;
	for (let i = 0; i < raw.length; i++) {
		pending |= raw.charCodeAt(i) << bits;
		bits += 8;
		while (bits >= 7 && offset < size) {
			const code = pending & 127;
			out[offset++] = code >= 64 ? code - 128 : code;
			pending >>>= 7;
			bits -= 7;
		}
	}
	if (pending !== 0 || offset !== size) throw new Error("Invalid packed weight padding");
	return out;
}

function validateTree(tree: Tree, featureCount: number): void {
	const seen = new Set<number>();
	function visit(index: number, depth: number): void {
		if (!Number.isInteger(index) || seen.has(index) || depth > 4)
			throw new Error("Invalid residual tree topology");
		seen.add(index);
		const node = tree[index];
		if (typeof node === "number" && Number.isFinite(node)) return;
		if (!Array.isArray(node) || node.length !== 4) throw new Error("Invalid residual node");
		const [feature, cutoff, left, right] = node;
		if (
			!Number.isInteger(feature) ||
			feature < 0 ||
			feature >= featureCount ||
			!Number.isFinite(cutoff)
		)
			throw new Error("Invalid residual split");
		visit(left, depth + 1);
		visit(right, depth + 1);
	}
	visit(0, 0);
	if (seen.size !== tree.length) throw new Error("Unexpected residual nodes");
}

function treeValue(tree: Tree, features: Float64Array): number {
	let node = tree[0]!;
	while (typeof node !== "number") {
		const [feature, cutoff, left, right] = node;
		node = tree[features[feature]! <= cutoff ? left : right]!;
	}
	return node;
}

function sigmoid(logit: number): number {
	if (logit >= 0) return 1 / (1 + Math.exp(-logit));
	const exp = Math.exp(logit);
	return exp / (1 + exp);
}

export function compileLocalModelRuntime(weights: ModelWeights) {
	const buckets = weights.hash_buckets;
	const features = weights.structural_features;
	const { thresholds, temperatures, trees } = weights;
	if (
		weights.version !== 2 ||
		weights.weight_bits !== 7 ||
		weights.feature_version !== FEATURE_VERSION ||
		buckets !== HASH_BUCKETS ||
		features.length !== STRUCTURAL_FEATURES.length ||
		!STRUCTURAL_FEATURES.every((f, i) => features[i] === f) ||
		weights.labels.length !== HEADS.length ||
		!HEADS.every((head, i) => weights.labels[i] === head) ||
		thresholds.length !== HEADS.length ||
		thresholds.some((t) => !Number.isFinite(t) || t < 0 || t > 1) ||
		temperatures.length !== HEADS.length ||
		temperatures.some((t) => !Number.isFinite(t) || t <= 0) ||
		trees.length !== 2
	) {
		throw new Error("Unsupported Clearfeed local model contract");
	}

	const inputs = buckets + features.length;
	const layer1 = validateLayer(weights.layer1, HIDDEN_SIZE, inputs);
	const layer2 = validateLayer(weights.layer2, HEADS.length, HIDDEN_SIZE);
	const { scale: l1Scale, bias: l1Bias } = weights.layer1;
	const { scale: l2Scale, bias: l2Bias } = weights.layer2;
	for (const group of trees)
		for (const tree of group) validateTree(tree, features.length + HEADS.length);

	// Transpose once to keep contiguous weight reads for each populated input.
	const inputMajor = new Int8Array(layer1.length);
	for (let h = 0; h < HIDDEN_SIZE; h++) {
		for (let i = 0; i < inputs; i++) inputMajor[i * HIDDEN_SIZE + h] = layer1[h * inputs + i]!;
	}

	const forwardSparse = (sparse: SparseEntry[], tasteAdjustment = 0): number[] => {
		const hidden = new Float64Array(HIDDEN_SIZE);
		const tabular = new Float64Array(features.length + HEADS.length);
		for (const [index, value] of sparse) {
			const offset = index * HIDDEN_SIZE;
			for (let h = 0; h < HIDDEN_SIZE; h++)
				hidden[h] = hidden[h]! + value * inputMajor[offset + h]!;
			if (index >= buckets) tabular[index - buckets] = value;
		}
		for (let h = 0; h < HIDDEN_SIZE; h++)
			hidden[h] = Math.max(0, hidden[h]! * l1Scale + l1Bias[h]!);

		const logits = new Array<number>(HEADS.length);
		for (let c = 0; c < HEADS.length; c++) {
			const offset = c * HIDDEN_SIZE;
			let acc = 0;
			for (let h = 0; h < HIDDEN_SIZE; h++) acc += hidden[h]! * layer2[offset + h]!;
			logits[c] = acc * l2Scale + l2Bias[c]!;
			tabular[features.length + c] = logits[c]!;
		}
		for (let c = 0; c < trees.length; c++) {
			for (const tree of trees[c]!) logits[c] = logits[c]! + treeValue(tree, tabular);
		}
		const taste = Math.max(-0.75, Math.min(0.75, tasteAdjustment));
		return logits.map((logit, i) => sigmoid((logit - (i === 0 ? 0 : taste)) / temperatures[i]!));
	};

	const predictInput = (
		input: FeatureInput,
		personalWeights: PersonalWeights = {},
	): MultiHeadPrediction => {
		const sparse = extractSparseFeatures(input, buckets);
		let taste = 0;
		const coefficients = personalWeights.coefficients;
		if (coefficients?.length === TASTE_FEATURES.length) {
			for (let k = sparse.length - 1; k >= 0; k--) {
				const [index, value] = sparse[k]!;
				const i = index - buckets;
				if (i < 0) break;
				if (i < TASTE_SCALE.length) taste += (coefficients[i] ?? 0) * (value / TASTE_SCALE[i]!);
			}
		}
		const probs = forwardSparse(sparse, taste);
		let winner = -1;
		const triggers: Head[] = [];
		for (const [i, head] of HEADS.entries()) {
			const threshold = thresholds[i]!;
			if (threshold === 1 || probs[i]! < threshold) continue;
			triggers.push(head);
			if (winner !== 0 && (winner < 0 || probs[i]! > probs[winner]!)) winner = i;
		}
		const [phishing, spam, slop, engagement, rage] = probs as [
			number,
			number,
			number,
			number,
			number,
		];
		const heads = {
			phishing_scam: phishing,
			spam_bot: spam,
			ai_slop: slop,
			engagement_bait: engagement,
			ragebait: rage,
		};
		const clean = probs.reduce((all, p) => all * (1 - p), 1);
		return {
			label: winner < 0 ? "clean" : PRIMARY_LABELS[winner]!,
			confidence: winner < 0 ? clean : probs[winner]!,
			accepted: winner >= 0,
			probabilities: {
				clean,
				phishing_scam: phishing,
				spam_bot: spam,
				ai_slop: slop,
				engagement_farm: engagement,
				ragebait: rage,
			},
			heads,
			triggers,
		};
	};

	const predictPost = (
		post: Post,
		account?: Account,
		personalWeights: PersonalWeights = {},
		_now = Date.now(),
		context?: ModelContext,
	): MultiHeadPrediction => predictInput(toFeatureInput(post, account, context), personalWeights);

	return { predictPost, predictInput, forwardSparse };
}

export function compileLocalModel(weights: ModelWeights) {
	return compileLocalModelRuntime(weights).predictPost;
}

export const bundledModelRuntime = compileLocalModelRuntime(
	bundledWeights as unknown as ModelWeights,
);
// Callers that inject a predictor can still return the original primary-only result.
export type PredictLocalModel = (
	...args: Parameters<typeof bundledModelRuntime.predictPost>
) => Prediction;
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
	const coefficients = TASTE_FEATURES.map((_, i) =>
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
			v.vector.length === TASTE_FEATURES.length &&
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
		const vector = TASTE_FEATURES.map((f, i) => structural[f] / TASTE_SCALE[i]!);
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
