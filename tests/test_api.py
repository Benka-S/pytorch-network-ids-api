"""End-to-end tests for the v0.3 Flask Network IDS API (unittest + pytest compatible)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from app import MAX_BATCH_SIZE, create_app
from features import CLASSES, MODEL_VERSION

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_flows.json"


class TestNetworkIDSAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()
        with open(FIXTURE_PATH) as f:
            cls.samples = json.load(f)

    def _base_flow(self) -> dict:
        return dict(self.samples[0]["flow"])

    def test_health_endpoints(self) -> None:
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["model_version"], MODEL_VERSION)
        self.assertIn("temperature", body)
        self.assertIn("roc_auc", body)
        self.assertIn("pr_auc", body)
        self.assertIn("macro_f1", body)

        live = self.client.get("/health/live")
        self.assertEqual(live.status_code, 200)
        self.assertEqual(live.get_json()["status"], "alive")

        ready = self.client.get("/health/ready")
        self.assertEqual(ready.status_code, 200)
        rbody = ready.get_json()
        self.assertEqual(rbody["status"], "ready")
        self.assertIn("ids_model.pt", rbody["artifacts_sha256"])
        self.assertIn("preprocessor.joblib", rbody["artifacts_sha256"])

    def test_request_id_propagation(self) -> None:
        res = self.client.get("/health/live", headers={"X-Request-ID": "trace-abc-123"})
        self.assertEqual(res.headers.get("X-Request-ID"), "trace-abc-123")

    def test_metrics(self) -> None:
        res = self.client.get("/metrics")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["model_version"], MODEL_VERSION)
        self.assertIn("baselines", body)
        self.assertIn("multiclass_report", body)
        self.assertIn("threshold_curve_val", body)
        self.assertIn("artifacts_sha256", body)

    def test_predict_sample_flows(self) -> None:
        required_keys = {
            "is_attack",
            "attack_type",
            "attack_probability",
            "class_probabilities",
            "is_ood",
            "ood_score",
            "top_anomalies",
            "warnings",
            "threshold",
            "model_version",
        }
        for sample in self.samples:
            res = self.client.post("/predict", json=sample["flow"])
            self.assertEqual(res.status_code, 200, res.get_data(as_text=True))
            out = res.get_json()
            self.assertEqual(set(out.keys()), required_keys)
            self.assertIsInstance(out["is_attack"], bool)
            self.assertIsInstance(out["is_ood"], bool)
            self.assertIsInstance(out["warnings"], list)
            self.assertIn(out["attack_type"], CLASSES)
            self.assertEqual(out["is_attack"], out["attack_type"] != "normal")
            self.assertGreaterEqual(out["attack_probability"], 0.0)
            self.assertLessEqual(out["attack_probability"], 1.0)
            self.assertEqual(set(out["class_probabilities"].keys()), set(CLASSES))
            self.assertEqual(out["model_version"], MODEL_VERSION)

    def test_predict_threshold_override_and_unknown_cat_mode(self) -> None:
        base = self._base_flow()
        res = self.client.post("/predict?threshold=0.9", json=base)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["threshold"], 0.9)

        bad_thr = self.client.post("/predict?threshold=1.5", json=base)
        self.assertEqual(bad_thr.status_code, 400)

        unknown = {**base, "protocol_type": "sctp_experimental"}
        strict = self.client.post("/predict", json=unknown)
        self.assertEqual(strict.status_code, 400)

        lenient = self.client.post("/predict?allow_unknown_cat=true", json=unknown)
        self.assertEqual(lenient.status_code, 200)
        self.assertEqual(len(lenient.get_json()["warnings"]), 1)

    def test_predict_batch(self) -> None:
        flows = [s["flow"] for s in self.samples]
        res = self.client.post("/predict/batch", json={"flows": flows})
        self.assertEqual(res.status_code, 200, res.get_data(as_text=True))
        out = res.get_json()
        self.assertEqual(out["count"], len(flows))
        self.assertEqual(len(out["predictions"]), len(flows))
        self.assertEqual(
            out["attack_count"],
            sum(1 for p in out["predictions"] if p["is_attack"]),
        )

    def test_predict_rejects_invalid_payloads(self) -> None:
        base = self._base_flow()
        cases = [
            ("empty object", {}),
            ("non-numeric src_bytes", {**base, "src_bytes": "abc"}),
            ("bool duration", {**base, "duration": True}),
            ("unknown field", {**base, "made_up_field": 1}),
            ("negative duration", {**base, "duration": -1}),
            ("huge src_bytes", {**base, "src_bytes": 10**400}),
            ("rate above 1", {**base, "serror_rate": 1.2}),
            ("binary flag invalid", {**base, "logged_in": 2}),
            ("unknown protocol_type", {**base, "protocol_type": "bogus"}),
            ("non-string service", {**base, "service": 123}),
        ]
        for desc, payload in cases:
            with self.subTest(case=desc):
                res = self.client.post("/predict", json=payload)
                self.assertEqual(res.status_code, 400, f"{desc}: {res.get_data(as_text=True)}")
                self.assertIn("error", res.get_json())

    def test_predict_rejects_non_finite_json(self) -> None:
        base = self._base_flow()
        raw = json.dumps({**base, "duration": float("inf")})
        res = self.client.post("/predict", data=raw, content_type="application/json")
        self.assertEqual(res.status_code, 400)
        self.assertIn("error", res.get_json())

    def test_predict_rejects_invalid_batch(self) -> None:
        base = self._base_flow()
        bad_batches = [
            ("missing flows", {}),
            ("flows not list", {"flows": "nope"}),
            ("empty flows", {"flows": []}),
            ("invalid second item", {"flows": [base, {**base, "duration": -5}]}),
            ("oversized batch", {"flows": [base] * (MAX_BATCH_SIZE + 1)}),
        ]
        for desc, payload in bad_batches:
            with self.subTest(case=desc):
                res = self.client.post("/predict/batch", json=payload)
                self.assertEqual(res.status_code, 400, f"{desc}: {res.get_data(as_text=True)}")
                self.assertIn("error", res.get_json())
                if desc == "invalid second item":
                    self.assertEqual(res.get_json()["index"], 1)

    def test_api_key_auth_when_configured(self) -> None:
        authed_app = create_app(api_key="super-secret")
        authed_app.config["TESTING"] = True
        client = authed_app.test_client()

        base = self._base_flow()
        # Health remains accessible
        self.assertEqual(client.get("/health/live").status_code, 200)
        # Predict requires matching X-API-Key
        self.assertEqual(client.post("/predict", json=base).status_code, 401)
        self.assertEqual(
            client.post("/predict", json=base, headers={"X-API-Key": "wrong"}).status_code,
            401,
        )
        self.assertEqual(
            client.post("/predict", json=base, headers={"X-API-Key": "super-secret"}).status_code,
            200,
        )

    def test_404_returns_json(self) -> None:
        res = self.client.get("/does-not-exist")
        self.assertEqual(res.status_code, 404)
        self.assertIn("error", res.get_json())


if __name__ == "__main__":
    unittest.main()
