# Medical Imaging Backend (FastAPI)

Production-style backend for DermaMNIST skin-lesion classification using ResNet50 and CNN+Transformer hybrid models.

## Architecture

```
backend/
  api/
    main.py
  models/
    cnn_baseline.py
    cnn_transformer.py
  services/
    preprocessing.py
    inference.py
  training/
    train.py
  Dockerfile
  requirements.txt
```

## Model Pipeline

1. Load model weights (`.pt` or `.h5`) with `ModelService`
2. Preprocess image (RGB conversion, resize to 224x224, ImageNet normalization)
3. Run inference and softmax
4. Return:
   - `prediction`
   - `confidence`
   - `top_3`
   - `probabilities`
  - `heatmap_base64` (attention heatmap visualization stub)

## API Endpoints

- `POST /predict` - image upload inference
- `POST /chat` - rule-based text response, or image+query inference
- `GET /model-info` - model metadata
- `GET /health` - health check

## Training

Dataset:

```
DermaMNIST (MedMNIST v2 / HAM10000)
Task: 7-class classification
Resolution: 224x224 RGB
Split: train / val / test
```

Run training (downloads DermaMNIST automatically):

```bash
python training/train.py --model all --epochs 12 --img-size 224 --out-dir weights
```

Outputs:
- `weights/resnet50_dermamnist.pt`
- `weights/hybrid_dermamnist.pt`

## Run Locally

```bash
pip install -r requirements.txt
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Configure model via environment variables (`.env.example`):
- `MODEL_TYPE=resnet50|hybrid` (aliases: `cnn_baseline`, `cnn_transformer`)
- `MODEL_WEIGHTS=weights/resnet50_dermamnist.pt`
- `MODEL_IMAGE_SIZE=224`
- `MODEL_CLASSES=Actinic keratoses (AKIEC),Basal cell carcinoma (BCC),Benign keratosis-like (BKL),Dermatofibroma (DF),Melanoma (MEL),Melanocytic nevi (NV),Vascular lesions (VASC)`

Optional LLM chat (Gemini free-tier):
- `GEMINI_API_KEY=...`
- `GEMINI_MODEL=gemini-1.5-flash`

Optional LLM chat (OpenAI):
- `OPENAI_API_KEY=...`
- `OPENAI_MODEL=gpt-4o-mini`

For your own trained files, place them in `backend/provided_models/` (for example `model_1.pth` and `model_2.pth`) and set `MODEL_WEIGHTS` to the file you want to serve.

## Docker

```bash
docker build -t medvision-backend .
docker run -p 8000:8000 --env-file .env.example medvision-backend
```
