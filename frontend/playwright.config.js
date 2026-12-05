import { defineConfig } from '@playwright/test';
import { fileURLToPath } from 'node:url';

const frontend = fileURLToPath(new URL('.', import.meta.url));
const external = process.env.MINDSCREEN_E2E_URL;
const local = 'http://127.0.0.1:5193';

export default defineConfig({
  testDir: './tests',
  timeout: 60000,
  workers: 1,
  use: {
    baseURL: external || local,
    launchOptions: process.env.MINDSCREEN_CHROME ? { executablePath: process.env.MINDSCREEN_CHROME } : {},
  },
  webServer: external ? undefined : [
    {
      command: `"${process.env.MINDSCREEN_PYTHON || 'python'}" tests/serve_test_api.py`,
      cwd: frontend,
      url: 'http://127.0.0.1:8193/api/health',
      timeout: 90000,
      reuseExistingServer: false,
    },
    {
      command: 'npm run dev -- --host 127.0.0.1 --port 5193 --strictPort',
      cwd: frontend,
      url: local,
      env: { VITE_API_BASE_URL: 'http://127.0.0.1:8193/api' },
      reuseExistingServer: false,
    },
  ],
});
