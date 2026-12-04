import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the browser calls /api/..., and Vite forwards it to the FastAPI backend.
//   npm run dev                     -> backend on http://localhost:8000
//   API_PORT=8001 npm run dev       -> backend on another port (e.g. when 8000 is used by something else)
const target = process.env.API_URL || `http://localhost:${process.env.API_PORT || 8000}`;

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": { target, changeOrigin: true, rewrite: (path) => path.replace(/^\/api/, "") } },
  },
  test: { environment: "jsdom", setupFiles: ["./src/setupTests.js"], globals: true },
});
