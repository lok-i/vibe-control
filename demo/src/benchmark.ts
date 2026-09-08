import { loadAssets } from "./assets";
import { PlannerRuntime } from "./planner/runtime";
import { readCube } from "./planner/sight";
import { ReposeSim, type EpisodePerturbation } from "./runtime/mujoco";
import { BrowserPolicy } from "./runtime/policy";
import { ReposeViewer } from "./runtime/viewer";
import { COLORS } from "./types";

interface TrialResult {
  trial: number;
  seed: number;
  perturbation: EpisodePerturbation | null;
  target: number;
  targetName: string;
  success: boolean;
  uiSolved: boolean;
  stableAfterSolve: boolean;
  steps: number;
  simSeconds: number;
  wallSeconds: number;
  finalColor: number;
  finalColorName: string;
  minRootHeight: number;
  fallen: boolean;
  usedApproach: boolean;
  usedSearch: boolean;
  acts: string[];
}

interface BenchmarkResult {
  protocol: Record<string, unknown>;
  startedAt: string;
  finishedAt: string;
  wallSeconds: number;
  results: TrialResult[];
}

declare global {
  interface Window {
    benchmarkDone?: boolean;
    benchmarkResult?: BenchmarkResult;
    benchmarkError?: string;
  }
}

const query = new URLSearchParams(window.location.search);
const profile = query.get("planner") ?? "v9_3_web";
const explicitTargets = query.get("targets")
  ?.split(",")
  .map(Number)
  .filter((value) => Number.isInteger(value) && value >= 0 && value < COLORS.length);
const trialOffset = Math.max(0, Number(query.get("trialOffset") ?? 0));
const trialCount = explicitTargets?.length ?? Math.max(1, Number(query.get("trials") ?? 6));
const maxSteps = Math.max(1, Number(query.get("maxSteps") ?? 3000));
const verifySteps = Math.max(1, Number(query.get("verifySteps") ?? 75));
const seedBase = Number(query.get("seed") ?? 0x5eed1234) >>> 0;
const perturb = query.get("perturb") !== "0";

function requireElement<T extends HTMLElement>(selector: string): T {
  const element = document.querySelector<T>(selector);
  if (!element) throw new Error(`missing ${selector}`);
  return element;
}

const status = requireElement<HTMLPreElement>("#status");

function progress(_fraction: number, detail: string): void {
  status.textContent = detail;
}

function schedule(count: number): number[] {
  const out = Array.from({ length: count }, (_, index) => index % COLORS.length);
  let state = seedBase;
  for (let index = out.length - 1; index > 0; index -= 1) {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    const swap = (state >>> 0) % (index + 1);
    [out[index], out[swap]] = [out[swap] ?? 0, out[index] ?? 0];
  }
  return out;
}

async function run(): Promise<void> {
  const startedAt = new Date().toISOString();
  const benchmarkStarted = performance.now();
  const assets = await loadAssets(progress, profile);
  if (query.has("entryVel")) {
    assets.planner.config.entry_match_velocity = query.get("entryVel") !== "0";
  }
  if (query.has("sourceTilt")) {
    assets.planner.config.entry_hold_source_tilt = query.get("sourceTilt") !== "0";
  }
  if (query.has("angularVel")) {
    assets.planner.config.entry_angular_velocity = query.get("angularVel") !== "0";
  }
  if (query.has("recovery")) {
    assets.planner.config.recovery_transitions = query.get("recovery") !== "0";
  }
  const sim = await ReposeSim.create(assets.bundle, assets.policy, progress);
  const viewer = new ReposeViewer(
    sim,
    requireElement<HTMLElement>("#viewer"),
    requireElement<HTMLCanvasElement>("#attention"),
  );
  const policy = await BrowserPolicy.create(assets.encoder, assets.policy, progress);
  const planner = new PlannerRuntime(assets.planner, assets.table, assets.references, assets.policy);
  const results: TrialResult[] = [];

  try {
    const targetSchedule = explicitTargets ?? schedule(trialCount);
    for (const [trialIndex, target] of targetSchedule.entries()) {
      const trialStarted = performance.now();
      const seed = (seedBase + trialOffset + trialIndex) >>> 0;
      const perturbation = perturb ? sim.resetPerturbed(seed) : (sim.reset(), null);
      const initialRoot = sim.rootPose();
      planner.reset(initialRoot.quat);
      planner.requestTarget(target);
      policy.reset(sim);
      let pixels = viewer.renderHead();
      let minRootHeight = Number(initialRoot.pos[2]);
      let uiSolved = false;
      let uiSolvedStep = -1;
      let fell = false;
      let steps = 0;
      let lastAct = "";
      let usedApproach = false;
      let usedSearch = false;
      const acts: string[] = [];

      for (; steps < maxSteps; steps += 1) {
        const root = sim.rootPose();
        const cube = sim.cubePose();
        minRootHeight = Math.min(minRootHeight, Number(root.pos[2]));
        if (Number(root.pos[2]) < 0.45) {
          fell = true;
          break;
        }
        const read = readCube(root.pos, root.quat, cube.pos, cube.quat);
        planner.update(
          read,
          policy.cameraOmega(sim),
          root.pos,
          root.quat,
          cube.pos,
          sim.jointPosition(),
        );
        const view = planner.view();
        usedApproach ||= view.mode === "approach" || view.clipLabel.includes("approach");
        usedSearch ||= view.clipLabel.startsWith("search");
        if (view.clipLabel !== "—" && view.clipLabel !== lastAct) {
          acts.push(view.clipLabel);
          lastAct = view.clipLabel;
        }
        if (!uiSolved && view.stagedTarget === null && view.targetColor === target && view.solved) {
          uiSolved = true;
          uiSolvedStep = steps;
        }
        if (uiSolved && steps - uiSolvedStep >= verifySteps) break;

        const output = await policy.infer(sim, pixels, planner.horizon(), view.targetColor);
        sim.applyAction(output.action);
        for (let physicsStep = 0; physicsStep < sim.policy.control.decimation; physicsStep += 1) {
          sim.stepPhysics();
        }
        planner.advance();
        pixels = viewer.renderHead();
      }

      const finalRoot = sim.rootPose();
      const finalCube = sim.cubePose();
      const finalRead = readCube(finalRoot.pos, finalRoot.quat, finalCube.pos, finalCube.quat);
      const fallen = fell || minRootHeight < 0.45 || Number(finalRoot.pos[2]) < 0.45;
      const stableAfterSolve = uiSolved && finalRead.ok && finalRead.color === target && !fallen;
      const result: TrialResult = {
        trial: trialOffset + trialIndex + 1,
        seed,
        perturbation,
        target,
        targetName: COLORS[target] ?? "unknown",
        success: stableAfterSolve,
        uiSolved,
        stableAfterSolve,
        steps,
        simSeconds: Number(sim.data.time),
        wallSeconds: (performance.now() - trialStarted) / 1000,
        finalColor: finalRead.color,
        finalColorName: finalRead.color >= 0 ? (COLORS[finalRead.color] ?? "unknown") : "unstable",
        minRootHeight,
        fallen,
        usedApproach,
        usedSearch,
        acts,
      };
      results.push(result);
      status.textContent = JSON.stringify({ completed: results.length, total: trialCount, latest: result }, null, 2);
      console.log("BENCHMARK_TRIAL", JSON.stringify(result));
    }
  } finally {
    viewer.dispose();
    sim.dispose();
  }

  const benchmarkResult: BenchmarkResult = {
    protocol: {
      profile,
      plannerVersion: assets.planner.version,
      trials: trialCount,
      seedBase,
      perturb,
      targetSchedule: explicitTargets ? "explicit" : "balanced deterministic shuffle",
      perturbationEnvelope: perturb
        ? "paired robot yaw ±6°, cube x 0.66–0.92 m, cube y ±0.10 m, cube yaw ±180°"
        : "canonical keyframe",
      resetBeforeEachTrial: true,
      maxSteps,
      maxSimSeconds: maxSteps * assets.policy.control.step_dt,
      verifySteps,
      verifySimSeconds: verifySteps * assets.policy.control.step_dt,
      success: "UI solve, target remains on top, and root stays above 0.45 m through verification",
      rendering: "headless Chrome; required policy head camera only; no UI/orbit/attention rendering",
    },
    startedAt,
    finishedAt: new Date().toISOString(),
    wallSeconds: (performance.now() - benchmarkStarted) / 1000,
    results,
  };
  window.benchmarkResult = benchmarkResult;
  window.benchmarkDone = true;
  status.textContent = JSON.stringify(benchmarkResult, null, 2);
  console.log("BENCHMARK_DONE", JSON.stringify(benchmarkResult));
}

void run().catch((error: unknown) => {
  window.benchmarkError = error instanceof Error ? `${error.message}\n${error.stack ?? ""}` : String(error);
  window.benchmarkDone = true;
  status.textContent = window.benchmarkError;
  console.error("BENCHMARK_ERROR", error);
});
