"""Shared feature schema, validation, preprocessing, and anomaly scoring."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

MODEL_VERSION = "0.3.0"
MAX_VALUE = 1e12

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

CAT_COLS = ["protocol_type", "service", "flag"]
NUM_COLS = [c for c in COLUMNS if c not in CAT_COLS + ["label", "difficulty"]]
LOG_COLS = ["src_bytes", "dst_bytes"]

BINARY_COLS = {
    "land",
    "logged_in",
    "root_shell",
    "is_host_login",
    "is_guest_login",
}
RATE_COLS = {
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
}

CLASSES = ["normal", "dos", "probe", "r2l", "u2r"]
GROUPS = {
    "dos": (
        "back land neptune pod smurf teardrop "
        "apache2 mailbomb processtable udpstorm worm"
    ),
    "probe": "satan ipsweep nmap portsweep mscan saint",
    "r2l": (
        "guess_passwd ftp_write imap phf multihop warezmaster warezclient spy "
        "sendmail named snmpgetattack snmpguess xlock xsnoop httptunnel"
    ),
    "u2r": "buffer_overflow loadmodule rootkit perl ps sqlattack xterm",
}

TO_CLASS: dict[str, int] = {"normal": 0}
for _group, _names in GROUPS.items():
    for _name in _names.split():
        TO_CLASS[_name] = CLASSES.index(_group)


def apply_log_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Apply log1p to skewed byte-count columns on a copy of the frame."""
    out = df.copy()
    for col in LOG_COLS:
        out[col] = np.log1p(np.maximum(out[col].astype(float), 0.0))
    return out


def validate_flow(
    data: Any,
    prep: dict[str, Any],
    allow_unknown_cat: bool = False,
) -> list[str]:
    """Validate a single incoming JSON flow object against the model schema.

    Returns a list of non-fatal warnings (empty when strictly valid).
    """
    if not isinstance(data, dict):
        raise ValueError("each flow must be a JSON object")

    num_cols: list[str] = prep["num_cols"]
    cat_cols: list[str] = prep["cat_cols"]
    needed = set(num_cols) | set(cat_cols)

    missing = [c for c in num_cols + cat_cols if c not in data]
    extra = [c for c in data if c not in needed]
    if missing or extra:
        raise ValueError(f"missing={missing} unknown={extra}")

    for col in num_cols:
        val = data[col]
        if isinstance(val, bool) or not isinstance(
            val, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"{col} must be a finite number in [0, {MAX_VALUE:g}]")
        try:
            fval = float(val)
        except OverflowError as exc:
            raise ValueError(f"{col} must be a finite number in [0, {MAX_VALUE:g}]") from exc
        if not math.isfinite(fval) or not (0.0 <= fval <= MAX_VALUE):
            raise ValueError(f"{col} must be a finite number in [0, {MAX_VALUE:g}]")
        if col in RATE_COLS and not (0.0 <= fval <= 1.0):
            raise ValueError(f"{col} is a rate and must be in [0, 1]")
        if col in BINARY_COLS and fval not in (0.0, 1.0):
            raise ValueError(f"{col} is a binary flag and must be 0 or 1")

    warnings: list[str] = []
    for col in cat_cols:
        val = data[col]
        if not isinstance(val, str):
            raise ValueError(f"{col} must be a string")
        if val not in prep["_known_cats"][col]:
            if allow_unknown_cat:
                warnings.append(f"unknown {col}: {val!r} (encoded as all-zero vector)")
            else:
                raise ValueError(f"unknown {col}: {val!r}")
    return warnings


def prepare_prep_cache(prep: dict[str, Any]) -> dict[str, Any]:
    """Attach fast lookup sets for categorical validation (in-memory only)."""
    prep["_known_cats"] = {
        col: set(map(str, cats))
        for col, cats in zip(prep["cat_cols"], prep["encoder"].categories_, strict=True)
    }
    return prep


def transform_flows(
    flows: list[dict[str, Any]],
    prep: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Transform validated flow dicts into (model_matrix, log_numeric_matrix)."""
    df = pd.DataFrame(flows)
    df = apply_log_transform(df)
    x_num_log = df[prep["num_cols"]].to_numpy(dtype=np.float64)
    x_num_scaled = prep["scaler"].transform(df[prep["num_cols"]])
    x_cat = prep["encoder"].transform(df[prep["cat_cols"]])
    x = np.hstack([x_num_scaled, x_cat]).astype(np.float32)
    return x, x_num_log


def decide_predictions(
    bin_probs: np.ndarray,
    mc_probs: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Single source of truth for API and evaluation decisions.

    First applies the binary attack threshold. For flows flagged as attacks,
    picks the highest-scoring attack class (indices 1..K-1); otherwise 0 (normal).
    """
    is_attack = bin_probs >= threshold
    attack_class = 1 + np.argmax(mc_probs[:, 1:], axis=1)
    pred_class = np.where(is_attack, attack_class, 0)
    return is_attack, pred_class


def top_anomalies(
    x_num_log_row: np.ndarray,
    raw_flow: dict[str, Any],
    prep: dict[str, Any],
    top_k: int = 5,
    min_abs_z: float = 1.5,
) -> list[dict[str, Any]]:
    """Return top numeric features deviating from the normal training baseline."""
    means = prep["normal_means"]
    stds = prep["normal_stds"]
    num_cols = prep["num_cols"]

    z_scores = np.zeros_like(x_num_log_row, dtype=np.float64)
    valid = stds > 1e-6
    np.divide(x_num_log_row - means, stds, out=z_scores, where=valid)
    order = np.argsort(np.abs(z_scores))[::-1]

    anomalies: list[dict[str, Any]] = []
    for idx in order:
        z = float(z_scores[idx])
        if abs(z) < min_abs_z:
            break
        col = num_cols[int(idx)]
        anomalies.append({
            "feature": col,
            "value": float(raw_flow[col]),
            "z_score": round(z, 2),
            "direction": "high" if z > 0 else "low",
        })
        if len(anomalies) >= top_k:
            break
    return anomalies
