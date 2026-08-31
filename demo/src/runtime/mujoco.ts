import loadMujoco, { type MjData, type MjModel } from "@mujoco/mujoco";

import { fetchBuffer, fetchText } from "../assets";
import type { BundleManifest, PolicyManifest } from "../types";

export type MujocoModule = Awaited<ReturnType<typeof loadMujoco>>;

export class ReposeSim {
  readonly jointQpos: number[];
  readonly jointQvel: number[];
  readonly actuatorCtrl: number[];
  readonly rootBodyId: number;
  readonly cubeBodyId: number;

  private constructor(
    readonly mj: MujocoModule,
    readonly model: MjModel,
    readonly data: MjData,
    readonly policy: PolicyManifest,
  ) {
    this.jointQpos = [];
    this.jointQvel = [];
    this.actuatorCtrl = [];
    for (const name of policy.action.joint_names) {
      const joint = model.jnt(name);
      const actuator = model.actuator(name);
      this.jointQpos.push(Number(model.jnt_qposadr[joint.id]));
      this.jointQvel.push(Number(model.jnt_dofadr[joint.id]));
      this.actuatorCtrl.push(actuator.id);
      joint.delete();
      actuator.delete();
    }
    const root = model.body("pelvis");
    const cube = model.body("object");
    this.rootBodyId = root.id;
    this.cubeBodyId = cube.id;
    root.delete();
    cube.delete();
  }

  static async create(
    bundle: BundleManifest,
    policy: PolicyManifest,
    progress: (fraction: number, detail: string) => void,
  ): Promise<ReposeSim> {
    progress(0.16, "Starting MuJoCo WebAssembly…");
    const mj = await loadMujoco();
    const vfs = new mj.MjVFS();
    try {
      const files = bundle.files.filter((item) =>
        item.path === "scene/g1.xml" || item.path.startsWith("scene/meshes/"),
      );
      let loaded = 0;
      await Promise.all(files.map(async (item) => {
        const buffer = await fetchBuffer(item.path);
        const name = item.path.replace(/^scene\//, "");
        vfs.addBuffer(name, new Uint8Array(buffer));
        loaded += 1;
        progress(0.17 + 0.19 * (loaded / files.length), `Loading robot geometry ${loaded}/${files.length}`);
      }));
      const xml = await fetchText("scene/scene.xml");
      const model = mj.MjModel.from_xml_string(xml, vfs);
      const data = new mj.MjData(model);
      const sim = new ReposeSim(mj, model, data, policy);
      sim.reset();
      progress(0.38, "MuJoCo scene ready");
      return sim;
    } finally {
      vfs.delete();
    }
  }

  reset(): void {
    this.mj.mj_resetDataKeyframe(this.model, this.data, 0);
    this.mj.mj_forward(this.model, this.data);
  }

  jointPosition(out = new Float32Array(29)): Float32Array {
    for (let i = 0; i < this.jointQpos.length; i += 1) out[i] = this.data.qpos[this.jointQpos[i] ?? 0];
    return out;
  }

  jointVelocity(out = new Float32Array(29)): Float32Array {
    for (let i = 0; i < this.jointQvel.length; i += 1) out[i] = this.data.qvel[this.jointQvel[i] ?? 0];
    return out;
  }

  rootPose(): { pos: Float64Array; quat: Float64Array } {
    const body = this.data.body(this.rootBodyId);
    const pose = { pos: body.xpos as Float64Array, quat: body.xquat as Float64Array };
    body.delete();
    return pose;
  }

  cubePose(): { pos: Float64Array; quat: Float64Array } {
    const body = this.data.body(this.cubeBodyId);
    const pose = { pos: body.xpos as Float64Array, quat: body.xquat as Float64Array };
    body.delete();
    return pose;
  }

  applyAction(action: Float32Array): void {
    for (let i = 0; i < this.actuatorCtrl.length; i += 1) {
      const target = (this.policy.action.default_joint_pos[i] ?? 0)
        + (this.policy.action.scale[i] ?? 0) * (action[i] ?? 0);
      this.data.ctrl[this.actuatorCtrl[i] ?? 0] = target;
    }
  }

  stepPhysics(): void {
    this.mj.mj_step(this.model, this.data);
  }

  dispose(): void {
    this.data.delete();
    this.model.delete();
  }
}
