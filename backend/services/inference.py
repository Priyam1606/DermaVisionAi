"""Inference and explainability service for medical image chatbot."""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Literal

import httpx
import numpy as np
import torch
from PIL import Image

from models import BaselineCNN, CNNTransformerHybrid
from services.preprocessing import (
    get_original_array,
    load_pil_image,
    preprocess_for_tf,
    preprocess_for_torch,
    resize_shape,
    top_k_from_probs,
)


DEFAULT_CLASS_NAMES = [
    "Actinic keratoses (AKIEC)",
    "Basal cell carcinoma (BCC)",
    "Benign keratosis-like (BKL)",
    "Dermatofibroma (DF)",
    "Melanoma (MEL)",
    "Melanocytic nevi (NV)",
    "Vascular lesions (VASC)",
]


@dataclass
class InferenceResult:
    """Structured prediction result for API responses."""

    prediction: str
    confidence: float
    top_3: list[dict[str, float | str]]
    probabilities: dict[str, float]
    heatmap_base64: str
    explanation: str


class ModelService:
    """Loads trained weights and provides model inference methods."""

    def __init__(
        self,
        model_type: str | None = None,
        weights_path: str | None = None,
        image_size: int | None = None,
        class_names: list[str] | None = None,
    ) -> None:
        self.model_type = (model_type or os.getenv("MODEL_TYPE", "hybrid")).strip().lower()
        self.weights_path = weights_path if weights_path is not None else os.getenv("MODEL_WEIGHTS", "")
        self.image_size = image_size if image_size is not None else int(os.getenv("MODEL_IMAGE_SIZE", "224"))
        if class_names is not None:
            self.class_names = class_names
        else:
            class_env = os.getenv("MODEL_CLASSES", "")
            self.class_names = [item.strip() for item in class_env.split(",") if item.strip()] or DEFAULT_CLASS_NAMES

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.framework: Literal["torch", "tf"] = "torch"
        self.torch_model: torch.nn.Module | None = None
        self.tf_model: Any | None = None

        self._load_model()

    def _build_torch_model(self) -> torch.nn.Module:
        if self.model_type in {"cnn_baseline", "resnet50", "baseline"}:
            return BaselineCNN(num_classes=len(self.class_names))
        return CNNTransformerHybrid(num_classes=len(self.class_names))

    @staticmethod
    def _extract_state_dict(payload: Any) -> dict[str, Any]:
        if isinstance(payload, dict) and "state_dict" in payload:
            return payload["state_dict"]
        if isinstance(payload, dict):
            return payload
        raise ValueError("Unsupported checkpoint payload format.")

    def _build_hybrid_from_checkpoint(self, state_dict: dict[str, Any]) -> torch.nn.Module:
        classifier_weight = state_dict.get("classifier.weight")
        embed_dim = int(classifier_weight.shape[1]) if classifier_weight is not None else 256

        layer_ids: set[int] = set()
        for key in state_dict.keys():
            if key.startswith("transformer.layers."):
                parts = key.split(".")
                if len(parts) > 2 and parts[2].isdigit():
                    layer_ids.add(int(parts[2]))
        depth = max(layer_ids) + 1 if layer_ids else 2

        return CNNTransformerHybrid(
            num_classes=len(self.class_names),
            embed_dim=embed_dim,
            heads=8,
            depth=depth,
        )

    def _load_model(self) -> None:
        if not self.weights_path:
            self.torch_model = self._build_torch_model().to(self.device)
            self.torch_model.eval()
            return

        extension = os.path.splitext(self.weights_path)[1].lower()
        if extension in {".pt", ".pth"}:
            checkpoint_payload = torch.load(self.weights_path, map_location=self.device)
            state_dict = self._extract_state_dict(checkpoint_payload)

            if self.model_type in {"hybrid", "cnn_transformer"}:
                self.torch_model = self._build_hybrid_from_checkpoint(state_dict).to(self.device)
            else:
                self.torch_model = self._build_torch_model().to(self.device)

            self.torch_model.load_state_dict(state_dict, strict=False)
            self.torch_model.eval()
            self.framework = "torch"
            return

        self.torch_model = self._build_torch_model().to(self.device)
        self.torch_model.eval()

        if extension == ".h5":
            try:
                from tensorflow.keras.models import load_model  # type: ignore
            except Exception as exc:  # pragma: no cover
                raise RuntimeError(
                    "TensorFlow is required for .h5 models. Install tensorflow-cpu or provide a .pt file."
                ) from exc

            self.tf_model = load_model(self.weights_path)
            self.framework = "tf"
            return

        raise ValueError(f"Unsupported weight file extension: {extension}")

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        logits = logits - np.max(logits)
        exp_logits = np.exp(logits)
        return exp_logits / np.sum(exp_logits)

    def _torch_predict(self, image: Image.Image) -> np.ndarray:
        if self.torch_model is None:
            raise RuntimeError("Torch model is not initialized.")

        input_tensor = preprocess_for_torch(image, image_size=self.image_size).to(self.device)
        with torch.no_grad():
            logits = self.torch_model(input_tensor).squeeze(0).detach().cpu().numpy()
        return self._softmax(logits)

    def _tf_predict(self, image: Image.Image) -> np.ndarray:
        if self.tf_model is None:
            raise RuntimeError("TensorFlow model is not initialized.")
        tf_input = preprocess_for_tf(image, image_size=self.image_size)
        logits = np.asarray(self.tf_model.predict(tf_input, verbose=0)).squeeze()
        return self._softmax(logits)

    def _generate_heatmap_stub(self, image_array: np.ndarray) -> str:
        """Generate a placeholder attention-heatmap overlay and return base64 JPEG."""
        pil_image = Image.fromarray(image_array)
        target_width, target_height = resize_shape(image_array, max_side=512)
        pil_image = pil_image.resize((target_width, target_height))

        overlay = np.asarray(pil_image).astype(np.float32)
        height, width = overlay.shape[:2]

        y_grid, x_grid = np.mgrid[0:height, 0:width]
        center_x = width * 0.55
        center_y = height * 0.45
        sigma_x = max(width * 0.22, 1)
        sigma_y = max(height * 0.22, 1)
        heat = np.exp(-(((x_grid - center_x) ** 2) / (2 * sigma_x**2) + ((y_grid - center_y) ** 2) / (2 * sigma_y**2)))
        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-7)

        heat_rgb = np.zeros_like(overlay)
        heat_rgb[..., 0] = 255 * heat
        heat_rgb[..., 1] = 120 * heat
        heat_rgb[..., 2] = 30 * (1 - heat)

        blended = (0.62 * overlay + 0.38 * heat_rgb).clip(0, 255).astype(np.uint8)
        buffer = BytesIO()
        Image.fromarray(blended).save(buffer, format="JPEG", quality=90)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def predict(self, image_bytes: bytes) -> InferenceResult:
        """Run inference on uploaded image and return model outputs."""
        image = load_pil_image(image_bytes)
        probs = self._torch_predict(image) if self.framework == "torch" else self._tf_predict(image)

        if probs.ndim != 1:
            probs = probs.reshape(-1)

        if len(probs) != len(self.class_names):
            min_len = min(len(probs), len(self.class_names))
            probs = probs[:min_len]
            class_names = self.class_names[:min_len]
        else:
            class_names = self.class_names

        top_3 = top_k_from_probs(probabilities=probs, class_names=class_names, k=3)
        pred_index = int(np.argmax(probs))
        prediction = class_names[pred_index]
        confidence = float(probs[pred_index])

        probabilities = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
        explanation = (
            f"Model predicts {prediction} with {confidence * 100:.2f}% confidence. "
            "The attached attention heatmap is a placeholder visualization stub."
        )

        return InferenceResult(
            prediction=prediction,
            confidence=confidence,
            top_3=top_3,
            probabilities=probabilities,
            heatmap_base64=self._generate_heatmap_stub(get_original_array(image)),
            explanation=explanation,
        )

    def model_info(self) -> dict[str, Any]:
        """Return model metadata for API introspection."""
        return {
            "model_type": self.model_type,
            "framework": self.framework,
            "weights_path": self.weights_path or "random-init (no weights provided)",
            "device": str(self.device),
            "class_names": self.class_names,
            "image_size": self.image_size,
        }


def rule_based_chat_response(query: str) -> str:
    """Return a deterministic NLP response when no image is provided."""
    text = query.lower().strip()
    tokens = text.replace("?", " ").replace("!", " ").replace(",", " ").split()
    if not text:
        return (
            "Ask me about skin lesion classes, model comparison (ResNet50 vs Hybrid), "
            "risk factors, follow-up suggestions, or upload an image for classification."
        )
    if any(token in {"hello", "hi", "hey"} for token in tokens):
        return "Hello. I can assist with dermatology image AI results, class explanations, and model comparison guidance."
    if "help" in tokens or "what can you do" in text:
        return (
            "I can explain DermaMNIST classes, compare ResNet50 vs Hybrid outputs, "
            "interpret confidence scores, and suggest safe next steps for clinical review."
        )
    if "which model" in text or "better model" in text or "compare" in text:
        return (
            "For direct comparison, run the same image with both models from the UI selector. "
            "Use top-1 confidence, top-3 distribution, and consistency across repeated samples. "
            "In clinical workflows, prefer the model that gives better validation performance on your local dataset."
        )
    if "confidence" in text or "probability" in text or "score" in text:
        return (
            "Confidence is the top-1 probability after softmax. Review top-3 probabilities to gauge uncertainty. "
            "Low margins between classes suggest ambiguous cases and warrant clinical review."
        )
    if "class" in text or "label" in text or "categories" in text:
        return (
            "DermaMNIST classes include AKIEC, BCC, BKL, DF, MEL, NV, and VASC. "
            "These are dermoscopy categories used for AI classification, not a final diagnosis."
        )
    if "dataset" in text or "dermamnist" in text or "ham10000" in text:
        return (
            "The model is evaluated on DermaMNIST (MedMNIST v2, derived from HAM10000). "
            "Images are resized to 224x224 RGB with ImageNet normalization."
        )
    if "preprocess" in text or "normalization" in text or "augmentation" in text:
        return (
            "Preprocessing includes resize to 224x224, RGB conversion, and ImageNet mean/std normalization. "
            "Training uses mild flips/rotations and color jitter for robustness."
        )
    if "melanoma" in text or "bcc" in text or "akiec" in text or "bkl" in text or "df" in text or "vasc" in text:
        return (
            "The classifier labels are dermoscopic categories, not a final diagnosis. "
            "If a high-risk class such as melanoma is predicted, clinical review, dermoscopy, and biopsy decisions "
            "must be made by a qualified dermatologist."
        )
    if "doctor" in text or "treatment" in text or "prescription" in text or "medication" in text:
        return (
            "I can provide educational guidance, but I cannot prescribe treatment. "
            "Please use this output as decision support and refer the patient to a licensed dermatologist "
            "for examination and management."
        )
    if "risk" in text or "benign" in text or "malignant" in text:
        return (
            "AI labels estimate visual similarity to dermoscopy categories, not malignancy confirmation. "
            "High-risk concerns should be reviewed with dermoscopy and biopsy decisions by a clinician."
        )
    if "follow" in text or "next step" in text:
        return (
            "Suggested next steps: review image quality, compare both model outputs, consider dermoscopy, "
            "and escalate to clinical evaluation when uncertainty or high-risk labels appear."
        )
    if "thanks" in text or "thank" in text:
        return "You are welcome. If you have another case, upload a new image or ask a question."
    if "heatmap" in text or "attention" in text:
        return "Attention heatmaps highlight image regions influencing predictions. This API currently returns a visualization stub overlay in base64."
    if "model" in text or "architecture" in text:
        return "Two model options are supported: ResNet50 baseline and CNN+Transformer hybrid, both served via FastAPI inference endpoints."
    return (
        "Ask about model comparison, dataset details, class definitions, confidence interpretation, or upload an image for classification."
    )


async def gemini_chat_response(query: str) -> str | None:
    """Call Gemini API for more interactive chat responses when API key is available."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    model = os.getenv("GEMINI_MODEL", "gemini-1.5-flash").strip() or "gemini-1.5-flash"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    system_prompt = (
        "You are a dermatology assistant for this project. "
        "Project context: a DermaMNIST skin-lesion classifier with two models (ResNet50 baseline and CNN+Transformer hybrid). "
        "Answer specific questions clearly and concisely, grounded in this context. "
        "Do not give prescriptions or definitive diagnoses; provide educational guidance and advise clinical evaluation when needed."
    )
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": f"{system_prompt}\n\nUser question: {query}".strip(),
                    }
                ],
            }
        ]
    }

    debug = os.getenv("GEMINI_DEBUG", "").strip() == "1"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(url, params={"key": api_key}, json=payload)
            response.raise_for_status()
            data = response.json()
    except Exception as exc:
        if debug:
            print(f"Gemini request failed: {exc}")
        return None

    candidates = data.get("candidates") or []
    if not candidates:
        return None

    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    if not parts:
        return None

    text = parts[0].get("text")
    return text.strip() if isinstance(text, str) and text.strip() else None


async def ollama_chat_response(
    query: str,
    prediction: str | None = None,
    confidence: float | None = None,
    top_3: list[dict] | None = None,
) -> str | None:
    """Call local Ollama API for interactive chat responses with optional prediction context."""
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    ollama_model = os.getenv("OLLAMA_MODEL", "mistral").strip() or "mistral"
    ollama_timeout = float(os.getenv("OLLAMA_TIMEOUT", "25").strip() or "25")
    ollama_max_tokens = int(os.getenv("OLLAMA_MAX_TOKENS", "90").strip() or "90")
    ollama_max_tokens_with_prediction = int(
        os.getenv("OLLAMA_MAX_TOKENS_WITH_PREDICTION", "140").strip() or "140"
    )
    ollama_num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "1024").strip() or "1024")
    ollama_keep_alive = os.getenv("OLLAMA_KEEP_ALIVE", "15m").strip() or "15m"
    
    url = f"{ollama_base_url}/api/generate"
    
    system_prompt = (
        "You are a dermatology AI assistant for DermaMNIST classes: AKIEC, BCC, BKL, DF, MEL, NV, VASC. "
        "Give high-quality, practical, non-alarmist educational responses. "
        "Never provide definitive diagnosis or treatment prescription. "
        "When model output is available, use this format:\n"
        "1) Interpretation: what the predicted class means in plain language.\n"
        "2) Confidence meaning: briefly explain how reliable this confidence is.\n"
        "3) Alternatives: mention 1-2 top alternatives and why confusion may happen.\n"
        "4) Next step: practical safety advice and dermatologist follow-up trigger.\n"
        "Keep responses concise but informative (about 5-9 short sentences)."
    )
    
    # Build contextual prompt with prediction if available
    if prediction and confidence is not None:
        top_3_text = ""
        if top_3:
            top_3_text = "\nAlternative predictions:\n"
            for i, item in enumerate(top_3[1:3], 2):  # Get 2nd and 3rd predictions
                top_3_text += f"{i}. {item.get('label', 'Unknown')}: {item.get('probability', 0)*100:.1f}%\n"
        
        context = (
            f"Image Analysis Result:\n"
            f"Primary prediction: {prediction}\n"
            f"Confidence: {confidence*100:.1f}%{top_3_text}\n\n"
            f"User question: {query}"
        )
    else:
        context = f"User question: {query}"

    effective_num_predict = (
        ollama_max_tokens_with_prediction if prediction and confidence is not None else ollama_max_tokens
    )
    
    full_prompt = f"{system_prompt}\n\n{context}"
    payload = {
        "model": ollama_model,
        "prompt": full_prompt,
        "stream": False,
        "keep_alive": ollama_keep_alive,
        "options": {
            "temperature": 0.25,
            "num_predict": effective_num_predict,
            "num_ctx": ollama_num_ctx,
            "top_p": 0.9,
            "repeat_penalty": 1.08,
        },
    }

    try:
        async with httpx.AsyncClient(timeout=ollama_timeout) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
    except Exception as exc:
        debug = os.getenv("OLLAMA_DEBUG", "").strip() == "1"
        if debug:
            print(f"Ollama request failed: {type(exc).__name__}: {exc}")
        return None

    text = data.get("response", "").strip()
    return text if text else None


async def openai_chat_response(query: str) -> str | None:
    """Call OpenAI API for interactive chat responses when API key is available."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    url = "https://api.openai.com/v1/responses"

    system_prompt = (
        "You are a dermatology assistant for this project. "
        "Project context: a DermaMNIST skin-lesion classifier with two models (ResNet50 baseline and CNN+Transformer hybrid). "
        "Answer specific questions clearly and concisely, grounded in this context. "
        "Do not give prescriptions or definitive diagnoses; provide educational guidance and advise clinical evaluation when needed."
    )
    payload = {
        "model": model,
        "input": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
    }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                url,
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
    except Exception:
        return None

    output = data.get("output") or []
    if not output:
        return None

    content = output[0].get("content") or []
    if not content:
        return None

    text = content[0].get("text")
    return text.strip() if isinstance(text, str) and text.strip() else None
