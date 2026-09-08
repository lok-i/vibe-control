#!/usr/bin/env node

import { writeFile } from "node:fs/promises";

const [baseUrl, trialsText = "100", maxStepsText = "3000", concurrencyText = "6", output] =
  process.argv.slice(2);
if (!baseUrl) {
  throw new Error(
    "usage: run-paired-benchmark.mjs BASE_URL [trials] [max-steps] [concurrency] [output.json]",
  );
}
const trials = Math.max(1, Number(trialsText));
const maxSteps = Math.max(1, Number(maxStepsText));
const concurrency = Math.max(1, Number(concurrencyText));
const endpoint = "http://127.0.0.1:9222";
const seedBase = 0x5eed1234;
const profiles = ["v7_1", "v9_3_web"];

function targetSchedule(count) {
  const out = Array.from({ length: count }, (_, index) => index % 6);
  let state = seedBase;
  for (let index = out.length - 1; index > 0; index -= 1) {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    const swap = (state >>> 0) % (index + 1);
    [out[index], out[swap]] = [out[swap], out[index]];
  }
  return out;
}

async function runPage(url, timeout = 900_000) {
  const pageResponse = await fetch(`${endpoint}/json/new?${encodeURIComponent(url)}`, { method: "PUT" });
  if (!pageResponse.ok) throw new Error(`CDP page: HTTP ${pageResponse.status}`);
  const page = await pageResponse.json();
  const socket = new WebSocket(page.webSocketDebuggerUrl);
  const pending = new Map();
  let sequence = 0;
  socket.addEventListener("message", (event) => {
    const message = JSON.parse(String(event.data));
    const waiter = pending.get(message.id);
    if (!waiter) return;
    pending.delete(message.id);
    if (message.error) waiter.reject(new Error(message.error.message));
    else waiter.resolve(message.result);
  });
  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, { once: true });
    socket.addEventListener("error", reject, { once: true });
  });
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const id = ++sequence;
    pending.set(id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params }));
  });
  await send("Runtime.enable");
  const deadline = Date.now() + timeout;
  try {
    for (;;) {
      if (Date.now() > deadline) throw new Error(`page timed out: ${url}`);
      const evaluated = await send("Runtime.evaluate", {
        expression: "window.benchmarkDone ? ({done:true,error:window.benchmarkError,result:window.benchmarkResult}) : ({done:false})",
        returnByValue: true,
      });
      const value = evaluated.result.value;
      if (value.done) {
        if (value.error) throw new Error(value.error);
        return value.result;
      }
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
  } finally {
    await send("Target.closeTarget", { targetId: page.id }).catch(() => {});
    socket.close();
  }
}

async function pool(items, limit, worker) {
  const results = new Array(items.length);
  let next = 0;
  async function lane() {
    for (;;) {
      const index = next++;
      if (index >= items.length) return;
      results[index] = await worker(items[index], index);
    }
  }
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, lane));
  return results;
}

function summarize(results) {
  const successes = results.filter((item) => item.success).length;
  const fallen = results.filter((item) => item.fallen).length;
  const approach = results.filter((item) => item.usedApproach).length;
  const steps = results.reduce((total, item) => total + item.steps, 0);
  return {
    trials: results.length,
    successes,
    successRate: successes / results.length,
    fallen,
    fallRate: fallen / results.length,
    approachTrials: approach,
    meanSimSeconds: steps * 0.02 / results.length,
  };
}

const targets = targetSchedule(trials);
const jobs = [];
for (let trial = 0; trial < trials; trial += 1) {
  for (const profile of profiles) jobs.push({ trial, profile, target: targets[trial] });
}
const startedAt = new Date().toISOString();
const started = performance.now();
const pages = await pool(jobs, concurrency, async (job) => {
  const query = new URLSearchParams({
    planner: job.profile,
    targets: String(job.target),
    maxSteps: String(maxSteps),
    verifySteps: "75",
    perturb: "1",
    seed: String(seedBase),
    trialOffset: String(job.trial),
  });
  const result = await runPage(`${baseUrl}?${query}`);
  const trialResult = result.results[0];
  process.stderr.write(
    `${job.trial + 1}/${trials} ${job.profile} ${trialResult.targetName}: `
      + `${trialResult.success ? "PASS" : "FAIL"} ${trialResult.simSeconds.toFixed(1)}s\n`,
  );
  return { ...job, protocol: result.protocol, result: trialResult };
});

const byProfile = Object.fromEntries(profiles.map((profile) => [
  profile,
  pages.filter((item) => item.profile === profile)
    .sort((a, b) => a.trial - b.trial)
    .map((item) => item.result),
]));
const summary = Object.fromEntries(profiles.map((profile) => [profile, summarize(byProfile[profile])]));
const pairs = Array.from({ length: trials }, (_, trial) => {
  const v7 = byProfile.v7_1[trial];
  const v9 = byProfile.v9_3_web[trial];
  return {
    trial: trial + 1,
    target: targets[trial],
    seed: (seedBase + trial) >>> 0,
    v7Success: v7.success,
    v9Success: v9.success,
    outcome: v7.success === v9.success ? "tie" : (v9.success ? "v9-only" : "v7-only"),
  };
});
const report = {
  protocol: {
    trialsPerProfile: trials,
    pairedSeeds: true,
    seedBase,
    maxSteps,
    maxSimSeconds: maxSteps * 0.02,
    concurrency,
    perturbation: "robot yaw ±6°, cube x 0.66–0.92 m, cube y ±0.10 m, cube yaw ±180°",
  },
  startedAt,
  finishedAt: new Date().toISOString(),
  wallSeconds: (performance.now() - started) / 1000,
  summary,
  pairSummary: {
    v9Only: pairs.filter((item) => item.outcome === "v9-only").length,
    v7Only: pairs.filter((item) => item.outcome === "v7-only").length,
    ties: pairs.filter((item) => item.outcome === "tie").length,
  },
  pairs,
  results: byProfile,
};
if (output) await writeFile(output, `${JSON.stringify(report, null, 2)}\n`);
process.stdout.write(`${JSON.stringify({ ...report, results: undefined, pairs: undefined })}\n`);
