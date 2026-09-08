import { describe, expect, it } from "vitest";

import { quatYaw, yawQuat } from "../math";
import type {
  ApproachReferenceData,
  Plan,
  PlannerConfig,
  PlannerTable,
} from "../types";
import { ApproachController } from "./approach";
import type { CubeBelief } from "./belief";
import { Clips, stillPlan } from "./clips";
import { ScanController } from "./scan";
import { EMPTY_READ } from "./sight";
import {
  makeTransition,
  scanHoldSteps,
  scanSample,
  stillSample,
  transitionSample,
} from "./trajectory";

const cfg = {
  belief_window: 8,
  belief_min_votes: 3,
  belief_scan_after_reads: 8,
  scan_sweep_deg: 90,
  settle_steps: 40,
  scan_steps: 110,
  hold_tail: 15,
  stateful_scan: true,
  search_left_first: true,
  search_left_each_cycle: true,
  smooth_scan: true,
  scan_yaw_rate_deg: 45,
  scan_yaw_accel_deg: 180,
  approach_enabled: true,
  approach_enter_forward_m: 0.30,
  approach_enter_lateral_m: 0.10,
  approach_target_forward_m: 0.08,
  approach_max_step_m: 0.30,
  approach_turn_max_deg: 20,
  approach_turn_max_attempts: 3,
  approach_min_progress_m: 0.05,
  approach_max_attempts: 2,
  approach_no_progress_limit: 2,
  approach_escalate_window: true,
  approach_forward_only: true,
  approach_latch_blocked: true,
} as PlannerConfig;

function belief(reads: number, valid = false): CubeBelief {
  return {
    valid,
    blind: reads < 3,
    reads,
    poseOk: false,
    votes: 0,
    color: -1,
    pose: null,
    newest: EMPTY_READ,
  };
}

function clipCandidate(forward: number, lateral = 0): Plan {
  return {
    ...stillPlan(cfg),
    mode: "clip",
    clip: 55,
    row: 0,
    exit: 20,
    label: "R#55",
    delta: "R",
    cost: 1,
    entryForward: forward,
    entryLateral: lateral,
    entryTranslation: Math.hypot(forward, lateral),
    entryBearing: Math.atan2(lateral, forward),
  };
}

const source = {
  manifest: {
    schema: "vibe.repose.approach.v1",
    source_sha256: "test",
    fps: 50,
    frames: 100,
    windows: [
      { end: 92, distance: 0.352, travel_from_root: -0.116 },
      { end: 99, distance: 0.409, travel_from_root: -0.126 },
    ],
    arrays: {},
  },
  jointPos: new Float32Array(100 * 29),
  jointVel: new Float32Array(100 * 29),
  pelvisQuat: new Float32Array(100 * 4),
  pelvisLinVel: new Float32Array(100 * 3),
  pelvisAngVel: new Float32Array(100 * 3),
  contact: new Uint8Array(100 * 12),
} satisfies ApproachReferenceData;

describe("v9.3 decision policy", () => {
  it("acts on positive evidence immediately but waits for eight negative reads", () => {
    const clips = new Clips({} as PlannerTable, cfg, 4);
    expect(clips.decide(belief(3)).mode).toBe("settle");
    expect(clips.decide(belief(7)).mode).toBe("settle");
    expect(clips.decide(belief(8)).mode).toBe("scan");
  });

  it("searches counter-clockwise left, right, back and restarts left", () => {
    const scans = new ScanController(cfg);
    const raw = stillPlan(cfg, 0.2);
    const expected = [Math.PI / 2, -Math.PI, -Math.PI / 2, Math.PI / 2];
    for (const yaw of expected) {
      const plan = scans.shape(raw, belief(8), 0);
      expect(plan.yawOffset).toBeCloseTo(yaw, 7);
      expect(plan.searchScan).toBe(true);
      scans.commit(plan);
    }
  });

  it("keeps the proven 0.30 m web gate and guards longer walks", () => {
    const clips = new Clips({} as PlannerTable, cfg, 4);
    const approach = new ApproachController(cfg, source);
    expect(approach.shape(clipCandidate(0.256), belief(3), 0, clips).mode).toBe("clip");

    const walk = approach.shape(clipCandidate(0.40), belief(3), 0, clips);
    expect(walk).toMatchObject({ mode: "approach", approachWindow: 0, exit: 92 });
    approach.commit(walk, 0, clips);
    const second = approach.shape(clipCandidate(0.40), belief(3), 0, clips);
    approach.commit(second, 0, clips);
    expect(approach.shape(clipCandidate(0.40), belief(3), 0, clips).label)
      .toBe("approach blocked");
  });

  it("turns into a distant lateral entry before admitting a walk", () => {
    const clips = new Clips({} as PlannerTable, cfg, 4);
    const approach = new ApproachController(cfg, source);
    const turn = approach.shape(clipCandidate(0.4, 0.4), belief(3), 0, clips);
    expect(turn).toMatchObject({ mode: "scan", approachTurn: true, label: "turn->approach" });
    expect(turn.yawOffset).toBeCloseTo(Math.PI / 4, 7);
    const shaped = new ScanController(cfg).shape(turn, belief(3), clips.rungIndex);
    expect(shaped.hold).toBe(scanHoldSteps(turn.yawOffset, cfg));
  });

  it("can fall back to the proven clip instead of parking without an operator", () => {
    const webCfg = { ...cfg, approach_fallback_to_clip: true };
    const clips = new Clips({} as PlannerTable, webCfg, 4);
    const approach = new ApproachController(webCfg, source);
    const behind = clipCandidate(-0.40);
    expect(approach.shape(behind, belief(3), 0, clips)).toBe(behind);
  });

  it("can reserve web approach for initial reach without replacing the clip ladder", () => {
    const webCfg = { ...cfg, approach_before_first_clip_only: true };
    const clips = new Clips({} as PlannerTable, webCfg, 4);
    const approach = new ApproachController(webCfg, source);
    const far = clipCandidate(0.40);
    expect(approach.shape(far, belief(3), 0, clips).mode).toBe("approach");
    clips.commit(far);
    expect(approach.shape(far, belief(3), 0, clips)).toBe(far);
  });
});

describe("v9 motion seams", () => {
  it("produces endpoint-continuous Hermite positions and truthful velocities", () => {
    const q0 = new Float32Array(29);
    const q1 = new Float32Array(29);
    q1[0] = 1;
    const v1 = new Float32Array(29);
    v1[0] = 0.2;
    const transition = makeTransition(
      stillSample(q0, yawQuat(0)),
      stillSample(q1, yawQuat(Math.PI / 2), v1),
      2,
      60,
      0.6,
      0.6,
    );
    const first = transitionSample(transition, 0);
    const middle = transitionSample(transition, transition.steps / 2);
    const last = transitionSample(transition, transition.steps);
    expect(first.jointPos[0]).toBeCloseTo(0, 7);
    expect(last.jointPos[0]).toBeCloseTo(1, 7);
    expect(last.jointVel[0]).toBeCloseTo(0.2, 6);
    expect(quatYaw(last.pelvisQuat)).toBeCloseTo(Math.PI / 2, 6);
    expect(middle.rootAngVel[2]).toBeGreaterThan(0);
    expect(last.rootAngVel[2]).toBeCloseTo(0, 7);
  });

  it("uses an acceleration-limited scan with zero endpoint yaw rate", () => {
    const target = Math.PI / 2;
    const hold = scanHoldSteps(target, cfg);
    const ramp = hold - 2 * cfg.hold_tail;
    const first = scanSample(target, yawQuat(0), 0, hold, cfg);
    const middle = scanSample(target, yawQuat(0), ramp / 2, hold, cfg);
    const last = scanSample(target, yawQuat(0), ramp, hold, cfg);
    expect(quatYaw(first.quat)).toBeCloseTo(0, 7);
    expect(first.rate).toBeCloseTo(0, 7);
    expect(middle.rate).toBeGreaterThan(0);
    expect(quatYaw(last.quat)).toBeCloseTo(target, 6);
    expect(last.rate).toBeCloseTo(0, 7);
  });
});
