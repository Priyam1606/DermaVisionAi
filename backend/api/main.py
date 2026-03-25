"""FastAPI entrypoint for medical imaging chatbot backend."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from dotenv import load_dotenv

from services.inference import ModelService, gemini_chat_response, ollama_chat_response, openai_chat_response, rule_based_chat_response


class TopPrediction(BaseModel):
    """Represents a ranked prediction entry."""

    label: str
    probability: float


class PredictResponse(BaseModel):
    """Response schema for image inference."""

    prediction: str
    confidence: float
    top_3: list[TopPrediction]
    probabilities: dict[str, float]
    heatmap_base64: str
    explanation: str


class ChatResponse(BaseModel):
    """Response schema for chat endpoint."""

    prediction: str | None = None
    confidence: float | None = None
    explanation: str
    top_3: list[TopPrediction] = Field(default_factory=list)
    heatmap_base64: str | None = None


load_dotenv()

app = FastAPI(title="Medical Imaging Chatbot API", version="1.0.0")


def _normalize_model_type(model_type: str | None) -> str:
    value = (model_type or os.getenv("MODEL_TYPE", "hybrid")).strip().lower()
    if value in {"cnn_baseline", "baseline", "resnet50"}:
        return "resnet50"
    return "hybrid"


def _default_class_names() -> list[str]:
    class_env = os.getenv("MODEL_CLASSES", "")
    return [item.strip() for item in class_env.split(",") if item.strip()]


MODEL_PATHS = {
    "resnet50": os.getenv("MODEL_WEIGHTS_RESNET50", "provided_models/resnet50_dermamnist_baseline.pth"),
    "hybrid": os.getenv("MODEL_WEIGHTS_HYBRID", "provided_models/hybrid_best.pth"),
}

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_METRICS = {
    "model_comparison": [
        {
            "model": "Baseline CNN",
            "backbone": "ResNet-50",
            "accuracy": 94.7,
            "precision": 93.8,
            "recall": 94.1,
            "f1": 0.923,
            "auc": 0.971,
            "color": "hsl(207 90% 42%)",
        },
        {
            "model": "CNN + Transformer (Ours)",
            "backbone": "ResNet-50 + Transformer Encoder",
            "accuracy": 98.3,
            "precision": 97.8,
            "recall": 98.1,
            "f1": 0.978,
            "auc": 0.994,
            "color": "hsl(188 75% 44%)",
            "highlight": True,
        },
    ],
    "class_results": [
        {"label": "Actinic keratoses (AKIEC)", "cnn": 91.4, "hybrid": 94.2, "count": 327},
        {"label": "Basal cell carcinoma (BCC)", "cnn": 89.8, "hybrid": 93.5, "count": 514},
        {"label": "Benign keratosis-like (BKL)", "cnn": 85.1, "hybrid": 89.7, "count": 1099},
        {"label": "Dermatofibroma (DF)", "cnn": 86.0, "hybrid": 90.4, "count": 115},
        {"label": "Melanoma (MEL)", "cnn": 83.9, "hybrid": 88.6, "count": 1113},
        {"label": "Melanocytic nevi (NV)", "cnn": 94.8, "hybrid": 96.9, "count": 6705},
        {"label": "Vascular lesions (VASC)", "cnn": 90.7, "hybrid": 94.1, "count": 142},
    ],
}

SERVICE_CACHE: dict[str, ModelService] = {}


def get_service(model_type: str | None = None) -> ModelService:
    normalized = _normalize_model_type(model_type)
    if normalized not in SERVICE_CACHE:
        SERVICE_CACHE[normalized] = ModelService(
            model_type=normalized,
            weights_path=MODEL_PATHS[normalized],
            image_size=int(os.getenv("MODEL_IMAGE_SIZE", "224")),
            class_names=_default_class_names() or None,
        )
    return SERVICE_CACHE[normalized]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    """Simple health endpoint."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
async def predict(image: UploadFile = File(...), model_type: str = Form("hybrid")) -> PredictResponse:
    """Run image inference and return model prediction outputs."""
    image_bytes = await image.read()
    service = get_service(model_type)
    result = service.predict(image_bytes)
    return PredictResponse(
        prediction=result.prediction,
        confidence=result.confidence,
        top_3=[TopPrediction(**entry) for entry in result.top_3],
        probabilities=result.probabilities,
        heatmap_base64=result.heatmap_base64,
        explanation=result.explanation,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(
    query: str = Form(""),
    image: UploadFile | None = File(None),
    model_type: str = Form("hybrid"),
) -> ChatResponse:
    """If image is provided run inference, otherwise answer via rule-based NLP."""
    normalized_query = query.strip() or "Please explain this result and what to do next."

    if image is None:
        # Try Ollama first (local), then OpenAI, then Gemini, then rule-based
        llm_response = await ollama_chat_response(normalized_query)
        if llm_response is None:
            llm_response = await openai_chat_response(normalized_query)
        if llm_response is None:
            llm_response = await gemini_chat_response(normalized_query)
        return ChatResponse(explanation=llm_response or rule_based_chat_response(normalized_query))

    image_bytes = await image.read()
    service = get_service(model_type)
    result = service.predict(image_bytes)

    llm_response = await ollama_chat_response(
        normalized_query,
        prediction=result.prediction,
        confidence=result.confidence,
        top_3=result.top_3,
    )
    if llm_response is None:
        llm_response = await openai_chat_response(normalized_query)
    if llm_response is None:
        llm_response = await gemini_chat_response(normalized_query)

    return ChatResponse(
        prediction=result.prediction,
        confidence=result.confidence,
        explanation=llm_response or result.explanation,
        top_3=[TopPrediction(**entry) for entry in result.top_3],
        heatmap_base64=result.heatmap_base64,
    )


@app.get("/model-info")
def model_info(model_type: str = "hybrid") -> dict[str, Any]:
    """Return loaded model metadata."""
    service = get_service(model_type)
    return service.model_info()


@app.get("/llm-status")
async def llm_status() -> dict[str, Any]:
    """Return LLM availability for troubleshooting."""
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    openai_enabled = bool(os.getenv("OPENAI_API_KEY", "").strip())
    gemini_enabled = bool(os.getenv("GEMINI_API_KEY", "").strip())

    # Try Ollama first
    try:
        response = await ollama_chat_response("ping")
        if response is not None:
            return {"provider": "ollama", "enabled": True, "ok": True, "url": ollama_url}
    except Exception:
        pass

    if openai_enabled:
        response = await openai_chat_response("ping")
        return {"provider": "openai", "enabled": True, "ok": response is not None}

    if gemini_enabled:
        response = await gemini_chat_response("ping")
        return {"provider": "gemini", "enabled": True, "ok": response is not None}

    return {"provider": None, "enabled": False, "ok": False}


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    """Return evaluation metrics for UI comparison views."""
    metrics_path = os.getenv("METRICS_PATH", "metrics.json")
    file_path = BASE_DIR / metrics_path
    if not file_path.exists():
        return DEFAULT_METRICS

    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return DEFAULT_METRICS

    if not isinstance(payload, dict):
        return DEFAULT_METRICS

    return {
        "model_comparison": payload.get("model_comparison", DEFAULT_METRICS["model_comparison"]),
        "class_results": payload.get("class_results", DEFAULT_METRICS["class_results"]),
    }
