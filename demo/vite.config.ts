import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  publicDir: "public",
  build: {
    target: "es2022",
    assetsInlineLimit: 0,
    sourcemap: true,
    chunkSizeWarningLimit: 8_000,
    rollupOptions: {
      input: {
        demo: "index.html",
        benchmark: "benchmark.html",
      },
    },
  },
  server: {
    fs: { strict: true },
  },
});
