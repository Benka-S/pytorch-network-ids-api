"""Production-grade Flask REST API for PyTorch Network IDS (v0.3.0)."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import torch
from flask import Flask, Response, g, jsonify, request
from werkzeug.exceptions import HTTPException

from features import (
    MODEL_VERSION,
    decide_predictions,
    prepare_prep_cache,
    top_anomalies,
    transform_flows,
    validate_flow,
)
from model import DualHeadIDSModel

MAX_BATCH_SIZE = 500
MAX_CONTENT_LENGTH = 2 * 1024 * 1024  # 2 MB


class JsonFormatter(logging.Formatter):
    """Emit structured single-line JSON logs for container/SIEM ingestion."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_fields"):
            payload.update(record.extra_fields)
        return json.dumps(payload)


def _configure_logger() -> logging.Logger:
    logger = logging.getLogger("net_ids_api")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    logger.propagate = False
    return logger


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_artifacts(
    models_dir: str,
) -> tuple[DualHeadIDSModel, dict[str, Any], dict[str, Any], dict[str, str]]:
    prep_path = os.path.join(models_dir, "preprocessor.joblib")
    model_path = os.path.join(models_dir, "ids_model.pt")
    metrics_path = os.path.join(models_dir, "metrics.json")

    prep = prepare_prep_cache(joblib.load(prep_path))
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)

    model = DualHeadIDSModel(
        input_dim=int(ckpt["input_dim"]),
        n_classes=int(ckpt.get("n_classes", len(prep["classes"]))),
        hidden_dim=int(ckpt.get("hidden_dim", 128)),
        dropout=float(ckpt.get("dropout", 0.25)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with open(metrics_path) as f:
        metrics = json.load(f)

    checksums = {
        "ids_model.pt": _sha256(model_path),
        "preprocessor.joblib": _sha256(prep_path),
    }
    return model, prep, metrics, checksums


def _parse_threshold(default_threshold: float) -> float:
    raw = request.args.get("threshold")
    if raw is None:
        return default_threshold
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError("threshold must be a float in (0, 1)") from exc
    if not (0.0 < val < 1.0):
        raise ValueError("threshold must be in (0, 1)")
    return val


def _parse_bool_arg(name: str, default: bool = False) -> bool:
    raw = request.args.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes")


def _score_flows(
    model: DualHeadIDSModel,
    prep: dict[str, Any],
    flows: list[dict[str, Any]],
    threshold: float,
    warnings_per_flow: list[list[str]],
) -> list[dict[str, Any]]:
    x, x_num_log = transform_flows(flows, prep)
    classes: list[str] = prep["classes"]
    temperature = float(prep.get("temperature", 1.0))
    model_version = str(prep.get("model_version", MODEL_VERSION))
    ood_model = prep.get("ood_model")

    with torch.no_grad():
        bin_logits, mc_logits = model(torch.from_numpy(x))
        bin_probs = torch.sigmoid(bin_logits / temperature).numpy()
        mc_probs = torch.softmax(mc_logits, dim=1).numpy()

    if ood_model is not None:
        ood_scores = ood_model.decision_function(x)
        ood_flags = ood_model.predict(x) == -1
    else:
        ood_scores = np.zeros(len(flows), dtype=np.float64)
        ood_flags = np.zeros(len(flows), dtype=bool)

    is_attack_arr, pred_class_arr = decide_predictions(bin_probs, mc_probs, threshold)

    results: list[dict[str, Any]] = []
    for i, flow in enumerate(flows):
        score = float(bin_probs[i])
        is_attack = bool(is_attack_arr[i])
        probs_row = mc_probs[i]
        attack_type = classes[int(pred_class_arr[i])]
        results.append({
            "is_attack": is_attack,
            "attack_type": attack_type,
            "attack_probability": round(score, 4),
            "class_probabilities": {
                cls: round(float(probs_row[j]), 4) for j, cls in enumerate(classes)
            },
            "is_ood": bool(ood_flags[i]),
            "ood_score": round(float(ood_scores[i]), 4),
            "top_anomalies": top_anomalies(x_num_log[i], flow, prep),
            "warnings": warnings_per_flow[i],
            "threshold": round(threshold, 4),
            "model_version": model_version,
        })
    return results


def create_app(models_dir: str | None = None, api_key: str | None = None) -> Flask:
    """Application factory used by both dev server, Gunicorn, and tests."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
    logger = _configure_logger()

    resolved_dir = models_dir or os.getenv("MODELS_DIR", "models")
    configured_key = api_key if api_key is not None else os.getenv("API_KEY")
    model, prep, metrics, checksums = _load_artifacts(resolved_dir)
    app.extensions["ids_model"] = model
    app.extensions["ids_prep"] = prep
    app.extensions["ids_metrics"] = metrics
    app.extensions["ids_checksums"] = checksums

    def _require_api_key() -> tuple[Response, int] | None:
        if not configured_key:
            return None
        provided = request.headers.get("X-API-Key", "")
        if not hmac.compare_digest(provided, configured_key):
            return jsonify({"error": "invalid or missing API key"}), 401
        return None

    @app.before_request
    def _start_timer() -> None:
        g.start_time = time.perf_counter()
        g.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex

    @app.after_request
    def _log_request(response: Response) -> Response:
        response.headers["X-Request-ID"] = g.request_id
        latency_ms = round((time.perf_counter() - g.start_time) * 1000.0, 2)
        logger.info(
            "http_request",
            extra={
                "extra_fields": {
                    "request_id": g.request_id,
                    "method": request.method,
                    "path": request.path,
                    "status": response.status_code,
                    "latency_ms": latency_ms,
                    "remote_addr": request.remote_addr,
                }
            },
        )
        return response

    @app.errorhandler(HTTPException)
    def _handle_http_error(exc: HTTPException) -> tuple[Response, int]:
        return jsonify({"error": exc.description}), exc.code or 500

    @app.errorhandler(Exception)
    def _handle_unexpected(exc: Exception) -> tuple[Response, int]:
        logger.exception(
            "unhandled_error",
            extra={"extra_fields": {"request_id": g.get("request_id"), "error": str(exc)}},
        )
        return jsonify({"error": "internal server error"}), 500

    @app.get("/health")
    def health() -> Response:
        return jsonify({
            "status": "ok",
            "model": metrics.get("architecture", "DualHeadIDSModel"),
            "model_version": prep.get("model_version", MODEL_VERSION),
            "threshold": round(float(prep["threshold"]), 4),
            "temperature": round(float(prep.get("temperature", 1.0)), 4),
            "test_accuracy": metrics.get("accuracy"),
            "roc_auc": metrics.get("roc_auc"),
            "pr_auc": metrics.get("pr_auc"),
            "macro_f1": metrics.get("macro_f1"),
        })

    @app.get("/health/live")
    def health_live() -> Response:
        return jsonify({"status": "alive"})

    @app.get("/health/ready")
    def health_ready() -> tuple[Response, int] | Response:
        ready = model is not None and prep is not None
        return jsonify({
            "status": "ready" if ready else "not_ready",
            "model_version": prep.get("model_version", MODEL_VERSION),
            "artifacts_sha256": checksums,
        }), (200 if ready else 503)

    @app.get("/metrics")
    def get_metrics() -> Response:
        return jsonify({**metrics, "artifacts_sha256": checksums})

    @app.post("/predict")
    def predict() -> tuple[Response, int] | Response:
        auth_err = _require_api_key()
        if auth_err is not None:
            return auth_err

        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "send a JSON object with network flow fields"}), 400

        try:
            threshold = _parse_threshold(float(prep["threshold"]))
            allow_unknown = _parse_bool_arg("allow_unknown_cat", False)
            warnings = validate_flow(data, prep, allow_unknown_cat=allow_unknown)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        result = _score_flows(model, prep, [data], threshold, [warnings])[0]
        return jsonify(result)

    @app.post("/predict/batch")
    def predict_batch() -> tuple[Response, int] | Response:
        auth_err = _require_api_key()
        if auth_err is not None:
            return auth_err

        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("flows"), list):
            return jsonify({"error": "send a JSON object with a 'flows' list"}), 400

        flows = body["flows"]
        if len(flows) == 0:
            return jsonify({"error": "'flows' list must not be empty"}), 400
        if len(flows) > MAX_BATCH_SIZE:
            return jsonify({"error": f"batch size exceeds limit of {MAX_BATCH_SIZE}"}), 400

        try:
            threshold = _parse_threshold(float(prep["threshold"]))
            allow_unknown = _parse_bool_arg("allow_unknown_cat", False)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        warnings_list: list[list[str]] = []
        for idx, flow in enumerate(flows):
            try:
                warnings_list.append(validate_flow(flow, prep, allow_unknown_cat=allow_unknown))
            except ValueError as exc:
                return jsonify({"error": str(exc), "index": idx}), 400

        predictions = _score_flows(model, prep, flows, threshold, warnings_list)
        attack_count = sum(1 for item in predictions if item["is_attack"])
        return jsonify({
            "count": len(predictions),
            "attack_count": attack_count,
            "threshold": round(threshold, 4),
            "model_version": prep.get("model_version", MODEL_VERSION),
            "predictions": predictions,
        })

    return app


app = create_app()

if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    app.run(host=host, port=port)
