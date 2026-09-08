import { describe, expect, it } from "vitest";

import type { PlannerConfig, PlannerTable } from "../types";
import { quatToSixD, yawQuat } from "../math";
import { Belief } from "./belief";
import { Clips } from "./clips";
import { readCube } from "./sight";

const config = {
  belief_window: 8,
  belief_min_votes: 3,
} as PlannerConfig;

describe("browser planner contracts", () => {
  it("uses the same face-to-color order as the Repose scene", () => {
    const identity = readCube([0, 0, 0], [1, 0, 0, 0], [0.7, 0, 0.3048], [1, 0, 0, 0]);
    expect(identity.color).toBe(4); // +z = blue

    const redUp = readCube(
      [0, 0, 0],
      [1, 0, 0, 0],
      [0.7, 0, 0.3048],
      [Math.SQRT1_2, 0, -Math.SQRT1_2, 0],
    );
    expect(redUp.color).toBe(0); // +x rotated onto +z = red
  });

  it("requires the shipping three agreeing reads before acting", () => {
    const belief = new Belief(config);
    const read = readCube([0, 0, 0], [1, 0, 0, 0], [0.7, 0, 0.3048], [1, 0, 0, 0]);
    belief.push(read);
    belief.push(read);
    expect(belief.tally().valid).toBe(false);
    belief.push(read);
    expect(belief.tally()).toMatchObject({ valid: true, color: 4, votes: 3 });
  });

  it("reports solved only while the observed face matches the active target", () => {
    const read = readCube([0, 0, 0], [1, 0, 0, 0], [0.7, 0, 0.3048], [1, 0, 0, 0]);
    const clips = new Clips({} as PlannerTable, config, 4);
    expect(clips.solved).toBe(false);
    clips.observe({
      valid: true,
      blind: false,
      reads: 3,
      poseOk: true,
      votes: 3,
      color: 4,
      pose: read,
      newest: read,
    });
    expect(clips.solved).toBe(true);
    clips.setTarget(0);
    expect(clips.solved).toBe(false);
  });

  it("exposes the active rung in the fixed RRF turn ladder", () => {
    const clips = new Clips({} as PlannerTable, { ...config, pattern: "RRF" }, 5);
    const observe = (color: number) => clips.observe({
      valid: true,
      blind: false,
      reads: 3,
      poseOk: false,
      votes: 3,
      color,
      pose: null,
      newest: readCube([0, 0, 0], [1, 0, 0, 0], [0.7, 0, 0.3048], [1, 0, 0, 0]),
    });

    expect(clips.expectedTurn).toBe("R");
    observe(0);
    expect(clips.expectedTurn).toBe("R");
    observe(1);
    expect(clips.expectedTurn).toBe("R");
    observe(2);
    expect(clips.expectedTurn).toBe("F");
    observe(3);
    expect(clips.expectedTurn).toBe("R");
  });

  it("flattens rotation matrices exactly like matrix[..., :2].reshape", () => {
    const expected = [
      0, -1,
      1, 0,
      0, 0,
    ];
    quatToSixD(yawQuat(Math.PI / 2)).forEach((value, index) => {
      expect(value).toBeCloseTo(expected[index] ?? 0, 7);
    });
  });
});
