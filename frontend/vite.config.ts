import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/health": "http://127.0.0.1:8000",
      "/documents": "http://127.0.0.1:8000",
      "/ingest": "http://127.0.0.1:8000",
      "/search": "http://127.0.0.1:8000",
      "/compare": "http://127.0.0.1:8000",
      "/rag": "http://127.0.0.1:8000",
      "/benchmarks": "http://127.0.0.1:8000",
    },
  },
  build: {
    outDir: "../src/rag/api/static",
    emptyOutDir: true,
  },
});
