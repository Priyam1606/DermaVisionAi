# End-to-End Medical Imaging Chatbot

Portfolio-ready AI chatbot system with a FastAPI inference backend and an existing React UI.

## Project Structure

```
Minor/
  backend/    # FastAPI + model training/inference pipeline
  ui/         # Existing chatbot frontend (Vite + React)
```

See backend details in [backend/README.md](backend/README.md).

## End-to-End Flow

1. User sends text and optional medical image from the UI.
2. UI calls backend `POST /chat`.
3. If image exists:
   - backend preprocesses image (resize + normalize)
   - model runs inference
   - backend returns `prediction`, `confidence`, `top_3`, and base64 attention heatmap stub
4. If no image:
   - backend returns rule-based NLP response.

## Run Locally

### 1) Backend

```bash
cd backend
pip install -r requirements.txt
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 2) Frontend

```bash
cd ui
npm install
npm run dev
```

Optional frontend env:

```bash
# ui/.env
VITE_API_BASE_URL=http://localhost:8000
```

## Notes

- `.pt` weights are fully supported.
- `.h5` loading is supported if `tensorflow-cpu` is installed.
- Current attention heatmap output is a visualization stub intended for integration and UX flow.
