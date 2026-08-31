import { clamp } from "../math";
import type { Plan, PlannerConfig, PlannerTable } from "../types";
import type { CubeBelief } from "./belief";

const SLOTS = ["U", "D", "F", "B", "L", "R"];
const OTHER: Record<string, string> = { R: "B", L: "B", B: "R", F: "R" };

function still(cfg: PlannerConfig, yawOffset = 0): Plan {
  const mode = yawOffset === 0 ? "settle" : "scan";
  return {
    mode,
    clip: -1,
    entry: 0,
    exit: -1,
    label: mode,
    delta: "-",
    cost: Number.NaN,
    hold: mode === "scan" ? cfg.scan_steps : cfg.settle_steps,
    row: -1,
    sym: 0,
    yawOffset,
  };
}

export class Clips {
  private rung = 0;
  private stall = 0;
  private readonly tried = new Set<number>();
  private lastColor = -1;
  private done = false;

  constructor(
    private readonly table: PlannerTable,
    private readonly cfg: PlannerConfig,
    public targetColor: number,
  ) {}

  reset(): void {
    this.rung = 0;
    this.stall = 0;
    this.tried.clear();
    this.lastColor = -1;
    this.done = false;
  }

  setTarget(color: number): void {
    if (color === this.targetColor) return;
    this.targetColor = color;
    this.reset();
  }

  get solved(): boolean {
    return this.done;
  }

  observe(belief: CubeBelief): void {
    if (!belief.valid) return;
    if (this.lastColor >= 0 && this.lastColor !== belief.color) {
      this.rung += 1;
      this.stall = 0;
      this.tried.clear();
    }
    this.lastColor = belief.color;
    if (belief.color === this.targetColor) this.done = true;
  }

  decide(belief: CubeBelief): Plan {
    if (this.done || belief.blind) return still(this.cfg);
    if (!belief.valid || !belief.poseOk || belief.pose === null) {
      const full = (this.cfg.scan_sweep_deg * Math.PI) / 180;
      const sweep = belief.valid ? 0.25 * full : full;
      let yaw = clamp(belief.newest.hint, -sweep, sweep);
      if (Math.abs(yaw) < 0.25 * sweep) yaw = 0.25 * sweep * (yaw < 0 ? -1 : 1);
      return still(this.cfg, yaw);
    }
    return this.retrieve(belief.pose.pos[0], belief.pose.pos[1], belief.pose.phi);
  }

  commit(plan: Plan): void {
    if (plan.mode !== "clip") return;
    this.stall += 1;
    this.tried.add(plan.row);
  }

  private retrieve(xSee: number, ySee: number, phi: number): Plan {
    const pattern = this.cfg.pattern;
    let delta = pattern[this.rung % pattern.length] ?? "R";
    if (this.cfg.retry_limit > 0 && this.stall >= this.cfg.retry_limit) delta = OTHER[delta] ?? delta;

    const candidates: number[] = [];
    for (let row = 0; row < this.table.clip.length; row += 1) {
      if (this.table.clean[row] && SLOTS[this.table.delta[row] ?? -1] === delta && !this.tried.has(row)) {
        candidates.push(row);
      }
    }
    if (candidates.length === 0) {
      for (let row = 0; row < this.table.clip.length; row += 1) {
        if (this.table.clean[row] && SLOTS[this.table.delta[row] ?? -1] === delta) candidates.push(row);
      }
    }
    if (candidates.length === 0) return still(this.cfg);

    const cs = Math.cos(-phi);
    const sn = Math.sin(-phi);
    const x = -xSee;
    const y = -ySee;
    const live = [cs * x - sn * y, sn * x + cs * y, -phi];
    let bestRow = candidates[0] ?? 0;
    let bestSym = 0;
    let bestCost = Infinity;
    for (const row of candidates) {
      for (let sym = 0; sym < 4; sym += 1) {
        const a = sym * Math.PI / 2;
        const c = Math.cos(a);
        const s = Math.sin(a);
        const qx = this.table.qx[row] ?? 0;
        const qy = this.table.qy[row] ?? 0;
        const dx = c * qx - s * qy - (live[0] ?? 0);
        const dy = s * qx + c * qy - (live[1] ?? 0);
        const raw = (this.table.qth[row] ?? 0) + a - (live[2] ?? 0);
        const dth = Math.atan2(Math.sin(raw), Math.cos(raw));
        const cost = Math.hypot(dx, dy) + this.cfg.arm_radius * Math.abs(dth)
          + this.cfg.horizon_gain * Math.abs((this.table.exit_range[row] ?? 0) - this.cfg.stance_band_m);
        if (cost < bestCost) {
          bestCost = cost;
          bestRow = row;
          bestSym = sym;
        }
      }
    }
    const clip = this.table.clip[bestRow] ?? 0;
    return {
      mode: "clip",
      clip,
      entry: this.table.entry[bestRow] ?? 0,
      exit: this.table.exit[bestRow] ?? 0,
      label: `${delta}#${clip}`,
      delta,
      cost: bestCost,
      hold: 0,
      row: bestRow,
      sym: bestSym,
      yawOffset: 0,
    };
  }
}
