import {
  clamp,
  quatConjugate,
  quatMul,
  quatRotate,
  quatYaw,
  slerp,
  smoothstep,
  type Quat,
  yawQuat,
} from "../math";
import type {
  Plan,
  PlannerManifest,
  PlannerTable,
  PlannerView,
  PolicyManifest,
  ReferenceData,
  ReferenceHorizon,
} from "../types";
import { Belief } from "./belief";
import { Clips } from "./clips";
import type { CubeRead } from "./sight";

const FUTURE_STEPS = 10;
const FRAME_SKIP = 5;

interface Warp {
  psi: number;
  cube: [number, number];
}

function settlePlan(cfg: PlannerManifest["config"]): Plan {
  return {
    mode: "settle",
    clip: -1,
    entry: 0,
    exit: -1,
    label: "settle",
    delta: "-",
    cost: Number.NaN,
    hold: cfg.settle_steps,
    row: -1,
    sym: 0,
    yawOffset: 0,
  };
}

export class PlannerRuntime {
  readonly belief: Belief;
  readonly clips: Clips;
  private plan: Plan;
  private pending: Plan | null = null;
  private warp: Warp = { psi: 0, cube: [0, 0] };
  private age = 0;
  private anchorQuat: Quat = [1, 0, 0, 0];
  private stagedTarget: number | null = null;
  private lastSeen = -1;

  constructor(
    private readonly planner: PlannerManifest,
    private readonly table: PlannerTable,
    private readonly refs: ReferenceData,
    private readonly policy: PolicyManifest,
  ) {
    this.belief = new Belief(planner.config);
    this.clips = new Clips(table, planner.config, planner.initial_target_color);
    this.plan = settlePlan(planner.config);
  }

  reset(rootQuat: ArrayLike<number>): void {
    this.clips.reset();
    this.belief.clear();
    this.plan = settlePlan(this.planner.config);
    this.pending = null;
    this.age = 0;
    this.anchorQuat = yawQuat(quatYaw(rootQuat));
    this.stagedTarget = null;
    this.lastSeen = -1;
  }

  requestTarget(color: number): void {
    if (color === this.clips.targetColor && this.stagedTarget === null) return;
    this.stagedTarget = color;
  }

  update(
    read: CubeRead,
    cameraOmega: number,
    rootPos: ArrayLike<number>,
    rootQuat: ArrayLike<number>,
    cubePos: ArrayLike<number>,
  ): void {
    if (read.colorOk) this.lastSeen = read.color;
    if (this.plan.mode !== "clip" && cameraOmega < this.planner.config.omega_still) {
      this.belief.push(read);
    }
    const belief = this.belief.tally();
    this.clips.observe(belief);
    if (!this.finished()) return;

    if (this.plan.mode === "enter" && this.pending) {
      this.plan = this.pending;
      this.pending = null;
      this.clips.commit(this.plan);
      this.age = 0;
      this.belief.clear();
      return;
    }

    if (this.stagedTarget !== null) {
      this.clips.setTarget(this.stagedTarget);
      this.stagedTarget = null;
      this.belief.clear();
    }

    if (this.plan.mode === "clip") {
      this.plan = settlePlan(this.planner.config);
      this.anchorQuat = yawQuat(quatYaw(rootQuat));
      this.age = 0;
      this.belief.clear();
      return;
    }

    const next = this.clips.decide(this.belief.tally());
    this.age = 0;
    this.belief.clear();
    this.anchorQuat = yawQuat(quatYaw(rootQuat));
    if (next.mode !== "clip" || belief.pose === null) {
      this.plan = next;
      return;
    }

    const yaw = quatYaw(rootQuat);
    this.warp = {
      cube: [cubePos[0] ?? rootPos[0] ?? 0, cubePos[1] ?? rootPos[1] ?? 0],
      psi: yaw + belief.pose.phi - (this.table.ex_phi[next.row] ?? 0) + next.sym * Math.PI / 2,
    };
    this.pending = next;
    this.plan = {
      ...next,
      mode: "enter",
      label: next.label,
      hold: this.enterFrames(next, rootQuat),
    };
  }

  advance(): void {
    this.age += 1;
  }

  view(): PlannerView {
    const belief = this.belief.tally();
    return {
      mode: this.plan.mode,
      seenColor: this.lastSeen,
      targetColor: this.clips.targetColor,
      clipLabel: this.plan.mode === "settle" || this.plan.mode === "scan" ? "—" : this.plan.label,
      stagedTarget: this.stagedTarget,
      solved: this.clips.solved,
    };
  }

  horizon(): ReferenceHorizon {
    const jointPos = new Float32Array(FUTURE_STEPS * 29);
    const jointVel = new Float32Array(FUTURE_STEPS * 29);
    const pelvisQuat = new Float32Array(FUTURE_STEPS * 4);
    let rootLinVel: Float32Array = new Float32Array(3);
    let rootAngVel: Float32Array = new Float32Array(3);
    let contact: Float32Array = new Float32Array(12);

    for (let step = 0; step < FUTURE_STEPS; step += 1) {
      const ahead = step * FRAME_SKIP;
      if (this.plan.mode === "clip") {
        const frame = Math.min(this.plan.exit, this.plan.entry + this.age + ahead);
        this.copyFrame(frame, step, jointPos, jointVel, pelvisQuat);
        if (step === 0) {
          rootLinVel = this.localTwist(this.refs.pelvisLinVel, frame);
          rootAngVel = this.localTwist(this.refs.pelvisAngVel, frame);
          contact = Float32Array.from(this.refs.contact.subarray(frame * 12, frame * 12 + 12));
        }
      } else if (this.plan.mode === "enter" && this.pending) {
        const u = smoothstep((this.age + ahead) / Math.max(1, this.plan.hold));
        const frame = this.pending.entry;
        const q = slerp(this.anchorQuat, this.warpedQuat(frame), u);
        pelvisQuat.set(q, step * 4);
        for (let joint = 0; joint < 29; joint += 1) {
          const start = this.policy.action.default_joint_pos[joint] ?? 0;
          const end = this.refs.jointPos[frame * 29 + joint] ?? start;
          jointPos[step * 29 + joint] = start + u * (end - start);
          const du = 6 * clamp((this.age + ahead) / Math.max(1, this.plan.hold), 0, 1)
            * (1 - clamp((this.age + ahead) / Math.max(1, this.plan.hold), 0, 1));
          jointVel[step * 29 + joint] = (end - start) * du * 50 / Math.max(1, this.plan.hold);
        }
      } else {
        const span = Math.max(1, this.plan.hold - 2 * this.planner.config.hold_tail);
        const sweep = this.plan.yawOffset * clamp((this.age + ahead) / span, 0, 1);
        pelvisQuat.set(quatMul(yawQuat(sweep), this.anchorQuat), step * 4);
        jointPos.set(this.policy.action.default_joint_pos, step * 29);
      }
    }
    return { jointPos, jointVel, pelvisQuat, rootLinVel, rootAngVel, contact };
  }

  private copyFrame(
    frame: number,
    step: number,
    jointPos: Float32Array,
    jointVel: Float32Array,
    pelvisQuat: Float32Array,
  ): void {
    jointPos.set(this.refs.jointPos.subarray(frame * 29, frame * 29 + 29), step * 29);
    jointVel.set(this.refs.jointVel.subarray(frame * 29, frame * 29 + 29), step * 29);
    pelvisQuat.set(this.warpedQuat(frame), step * 4);
  }

  private warpedQuat(frame: number): [number, number, number, number] {
    const base = this.refs.pelvisQuat.subarray(frame * 4, frame * 4 + 4);
    return quatMul(yawQuat(this.warp.psi), base);
  }

  private localTwist(array: Float32Array, frame: number): Float32Array {
    const x = array[frame * 3] ?? 0;
    const y = array[frame * 3 + 1] ?? 0;
    const c = Math.cos(this.warp.psi);
    const s = Math.sin(this.warp.psi);
    const world = [c * x - s * y, s * x + c * y, array[frame * 3 + 2] ?? 0];
    return Float32Array.from(quatRotate(quatConjugate(this.warpedQuat(frame)), world));
  }

  private enterFrames(plan: Plan, rootQuat: ArrayLike<number>): number {
    let jointDelta = 0;
    for (let joint = 0; joint < 29; joint += 1) {
      jointDelta = Math.max(jointDelta, Math.abs(
        (this.refs.jointPos[plan.entry * 29 + joint] ?? 0)
        - (this.policy.action.default_joint_pos[joint] ?? 0),
      ));
    }
    const yawDelta = Math.abs(Math.atan2(
      Math.sin(quatYaw(this.warpedQuat(plan.entry)) - quatYaw(rootQuat)),
      Math.cos(quatYaw(this.warpedQuat(plan.entry)) - quatYaw(rootQuat)),
    ));
    const peak = 1.5 * 50 * Math.max(
      yawDelta / Math.max(1e-6, this.planner.config.enter_yaw_rate_deg * Math.PI / 180),
      jointDelta / Math.max(1e-6, this.planner.config.enter_joint_rate),
    );
    return Math.round(clamp(
      Math.ceil(peak),
      this.planner.config.lead_in_min_s * 50,
      this.planner.config.lead_in_max_s * 50,
    ));
  }

  private finished(): boolean {
    if (this.plan.mode === "clip") return this.age >= this.plan.exit - this.plan.entry;
    return this.age >= Math.max(1, this.plan.hold);
  }
}
