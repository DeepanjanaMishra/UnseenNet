# UNSEENNET

AI-powered network anomaly detection frontend for the accompanying Python autoencoder pipeline.

## Run the frontend

1. Install Node.js 20+.
2. Run `npm install`.
3. Copy `.env.example` to `.env` and set `VITE_API_BASE_URL` when an API is available.
4. Run `npm run dev`.

Without an API URL, the application operates in clearly labelled demo mode. CSV upload, validation, table preview, local result export, charts, filters, and navigation remain usable; predictions use isolated mock data in `src/data/demo.ts`.

To connect a backend, expose `POST /analyze` on `VITE_API_BASE_URL`; it should accept multipart form field `file` and return `{ threshold, flows }`.
