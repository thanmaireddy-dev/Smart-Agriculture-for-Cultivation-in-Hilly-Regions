// Vite configuration for the TerraWise frontend.
// The development server runs on http://127.0.0.1:5173 (strictPort: fail instead of
// silently moving to another port, so the URL in the README is always correct).
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: { host: '127.0.0.1', port: 5173, strictPort: true },
  preview: { host: '127.0.0.1', port: 4173, strictPort: true },
})
