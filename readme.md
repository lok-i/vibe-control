# ViBe Control

Project page for **ViBe: Visual Behavior Adaptation for Perceptive Humanoid Control**.

## Local preview

```bash
npm ci --prefix demo
npm test
npm run build
python3 -m http.server 4173 --bind 127.0.0.1
```

Open <http://127.0.0.1:4173/>.

The Repose demo is a self-contained browser application. Its exported models,
reference clips, robot meshes, planner tables, and runtime sidecars are tracked
under `demo/public/assets/`; generated `demo/dist/` output is not tracked.

## Media organization

Page media is tracked under `media/`, grouped first by type and then by section.
For example, the composed rollout videos live in `media/videos/rollouts/` and
their lightweight poster frames live in `media/images/rollouts/`. Keep future
sections in their own matching subdirectories so assets remain easy to locate.
