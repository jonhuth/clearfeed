// Measure the warmed JavaScript inference path, including features and routing.
// Run from a worktree with the locked corpus and Playwright Chromium available.
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { arch, cpus, platform, release, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { chromium } from "playwright";
import type { FeatureInput } from "../src/core/localModel";

const root = resolve(import.meta.dir, "..");
const baselineRef = "b7caaef2513bd2533a7a5e8908b0a017c8b49ac7";
const corpus = Bun.file(join(root, "ml/v2/data/eval.jsonl"));
const rows: FeatureInput[] = (await corpus.text())
	.trimEnd()
	.split("\n")
	.map((line) => JSON.parse(line));
const scratch = mkdtempSync(join(tmpdir(), "clearfeed-benchmark-"));

type Predict = (input: FeatureInput) => { confidence: number };
function measure(predict: Predict, samples: FeatureInput[]) {
	let checksum = 0;
	for (let n = 0; n < 2; n++) {
		for (const row of samples) checksum += predict(row).confidence;
	}
	// Batch wall-clock timings reduce browser timer rounding per post.
	const timings: number[] = [];
	const batch = 32;
	const passes = 5;
	let elapsed = 0;
	for (let run = 0; run < passes; run++) {
		for (let start = 0; start < samples.length; start += batch) {
			const slice = samples.slice(start, start + batch);
			const now = performance.now();
			for (const row of slice) checksum += predict(row).confidence;
			const duration = performance.now() - now;
			elapsed += duration;
			timings.push(duration / slice.length);
		}
	}
	if (!Number.isFinite(checksum)) throw new Error("Non-finite benchmark result");
	const sorted = timings.sort((a, b) => a - b);
	return {
		mean_ms: elapsed / (samples.length * passes),
		p50_ms: sorted[Math.floor(sorted.length * 0.5)],
		p95_ms: sorted[Math.floor(sorted.length * 0.95)],
	};
}

async function bundle(sourcePath: string) {
	const { outputs } = await Bun.build({
		entrypoints: [sourcePath],
		target: "browser",
		format: "esm",
	});
	return outputs[0]!.text();
}

try {
	const original = Bun.spawnSync(["git", "show", `${baselineRef}:src/core/localModel.ts`], {
		cwd: root,
	});
	if (original.exitCode !== 0) throw new Error(original.stderr.toString());
	const baselinePath = join(scratch, "v1.ts");
	writeFileSync(
		baselinePath,
		original.stdout
			.toString()
			.replace(
				'"./modelWeights.json"',
				JSON.stringify(join(root, "ml/artifacts/modelWeights.json")),
			),
	);
	const models = {
		v1: await bundle(baselinePath),
		v2: await bundle(join(root, "src/core/localModel.ts")),
	};
	const browser = await chromium.launch({ channel: "chromium", headless: true });
	try {
		const page = await browser.newPage();
		const toUrl = (source: string) =>
			`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`;
		const bunResults = [];
		const browserResults = [];
		for (const [version, source] of Object.entries(models)) {
			const path = join(scratch, `${version}.mjs`);
			writeFileSync(path, source);
			const runtime = (await import(path)).bundledModelRuntime;
			bunResults.push([version, measure(runtime.predictInput, rows)]);
			browserResults.push([
				version,
				await page.evaluate(
					async ({ url, inputs }) => {
						const model = await import(url);
						return model.measure(model.bundledModelRuntime.predictInput, inputs);
					},
					{ url: toUrl(`${source}\nexport const measure = ${measure.toString()};`), inputs: rows },
				),
			]);
		}
		console.log(
			JSON.stringify(
				{
					hardware: {
						cpu: cpus()[0]?.model,
						platform: platform(),
						release: release(),
						arch: arch(),
					},
					baseline_git_ref: baselineRef,
					dataset: "locked v2 eval",
					rows: rows.length,
					warmup_passes: 2,
					measured_passes: 5,
					batch_posts: 32,
					bun: { version: Bun.version, ...Object.fromEntries(bunResults) },
					chromium: { version: browser.version(), ...Object.fromEntries(browserResults) },
				},
				null,
				2,
			),
		);
	} finally {
		await browser.close();
	}
} finally {
	rmSync(scratch, { recursive: true, force: true });
}
