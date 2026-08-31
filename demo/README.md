# Repose

A self-contained browser demo using MuJoCo physics, a visual policy, and a local
planner. The models, reference clips, robot meshes, planner tables, and ONNX
Runtime sidecars under `public/assets/` are copied into `dist/` during the build.

```bash
npm ci
npm test
npm run build
```

The runtime has one 50 Hz control loop and one planner state. Modules under
`src/runtime/` and `src/planner/` provide the main debugging seams.
