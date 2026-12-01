// UTC calendar days keep receipts consistent when the device changes time zones.
export const RECEIPT_KEY = "clearfeed_receipt_v1";
const counters = [
	"phishingHidden",
	"slopHidden",
	"ragebaitHidden",
	"engagementHidden",
	"farmsHidden",
	"countryHidden",
	"finitePauses",
	"postsSeen",
] as const;
export type ReceiptCounter = (typeof counters)[number];
export type ReceiptTotals = Record<ReceiptCounter, number>;
export type ReceiptBuckets = Record<string, Partial<ReceiptTotals>>;
const dayKey = (now: number) => new Date(now).toISOString().slice(0, 10);
const zero = (): ReceiptTotals => ({
	phishingHidden: 0,
	slopHidden: 0,
	ragebaitHidden: 0,
	engagementHidden: 0,
	farmsHidden: 0,
	countryHidden: 0,
	finitePauses: 0,
	postsSeen: 0,
});

function recent(raw: unknown, now: number): ReceiptBuckets {
	const out: ReceiptBuckets = {};
	if (!raw || typeof raw !== "object") return out;
	for (let offset = 0; offset < 7; offset++) {
		const day = dayKey(now - offset * 86_400_000);
		const input = (raw as ReceiptBuckets)[day];
		if (!input || typeof input !== "object") continue;
		const bucket = zero();
		for (const key of counters) {
			const n = input[key];
			if (typeof n === "number" && Number.isSafeInteger(n) && n > 0) bucket[key] = n;
		}
		out[day] = bucket;
	}
	return out;
}

function add(to: ReceiptBuckets, from: ReceiptBuckets) {
	for (const [day, delta] of Object.entries(from)) {
		const bucket = (to[day] ??= {});
		for (const key of counters) bucket[key] = (bucket[key] ?? 0) + (delta[key] ?? 0);
	}
}

export function computeWeeklyReceipt(buckets: ReceiptBuckets, now = Date.now()) {
	const totals = zero();
	for (const bucket of Object.values(recent(buckets, now)))
		for (const key of counters) totals[key] += bucket[key] ?? 0;
	// Estimate six seconds of attention per filtered post.
	const filteredPosts =
		totals.phishingHidden +
		totals.slopHidden +
		totals.ragebaitHidden +
		totals.engagementHidden +
		totals.farmsHidden +
		totals.countryHidden;
	return { totals, filteredPosts, minutesSaved: filteredPosts / 10 };
}

export async function loadReceipt(): Promise<ReceiptBuckets> {
	try {
		return recent((await chrome.storage.local.get(RECEIPT_KEY))[RECEIPT_KEY], Date.now());
	} catch {
		return {};
	}
}

let pending: ReceiptBuckets = {};
let timer: ReturnType<typeof setTimeout> | undefined;
let writes = Promise.resolve();

export function recordReceipt(counter: ReceiptCounter, now = Date.now()) {
	const day = (pending[dayKey(now)] ??= {});
	day[counter] = (day[counter] ?? 0) + 1;
	timer ??= setTimeout(() => void flushReceipt(), 1000);
}

export function flushReceipt(): Promise<void> {
	clearTimeout(timer);
	timer = undefined;
	const delta = pending;
	pending = {};
	if (!Object.keys(delta).length) return writes;
	writes = writes.then(async () => {
		const write = async () => {
			const stored = await chrome.storage.local.get(RECEIPT_KEY);
			const buckets = recent(stored[RECEIPT_KEY], Date.now());
			add(buckets, delta);
			await chrome.storage.local.set({ [RECEIPT_KEY]: recent(buckets, Date.now()) });
		};
		try {
			if (globalThis.navigator?.locks) await navigator.locks.request(RECEIPT_KEY, write);
			else await write();
		} catch {
			add(pending, delta);
		}
	});
	return writes;
}
