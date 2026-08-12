# VehicleVision Professional Frontend

This is the final complete React + TypeScript frontend.

## Replace the old frontend

Rename the current `frontend` folder as a backup, then extract this package as `frontend`.

## Start

```powershell
cd C:\Users\admin\Desktop\VehicleVision\frontend
Copy-Item .env.example .env -Force
npm.cmd install
npm.cmd run build
npm.cmd run dev
```

Open `http://127.0.0.1:5173`.

Backend must run at `http://127.0.0.1:8000`.

## Important

- Load & Start recorded video automatically loads the file and starts the source.
- Live Monitor INITIALIZE also starts the source before initializing recognition.
- MJPEG video reconnects automatically.
- Vite development and preview ports must be allowed in backend CORS: 5173 and 4173.
