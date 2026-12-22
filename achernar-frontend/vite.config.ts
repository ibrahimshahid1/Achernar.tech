import { fileURLToPath, URL } from 'node:url';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { offlinePlan } from './offlinePlanPlugin';

export default defineConfig({
  plugins: [react(), tailwindcss(), offlinePlan()],
  resolve: {
    // "@/..." -> src/. Keep in step with tsconfig.json, tsconfig.app.json and
    // vitest.config.ts.
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  build: {
    rollupOptions: {
      treeshake: {
        // The instrument kit is pure components reached through one barrel
        // (components/instrument/index.ts). Declaring it side-effect free lets
        // an unused export drop with its imports: TimeSeries pulls in uPlot,
        // which belongs in the chart chunks, not the shell's initial JS
        // (plan 9.5 budgets).
        moduleSideEffects: (id) => !id.includes('/src/components/instrument/'),
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
});
