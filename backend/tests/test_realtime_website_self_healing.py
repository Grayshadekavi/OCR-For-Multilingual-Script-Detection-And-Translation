#!/usr/bin/env python3
"""
Automated Sandbox Verification Suite for:
1. Deployed Website Routes & Frontend Resilience Assets
2. Dynamic Healing Traffic Control (Token-Bucket Rate Limiting, Concurrency, Circuit Breaker)
3. Real-Time Website Problem Self-Healing (Malformed JSON, Corrupt Images, XSS Sanitization, Empty Input)
4. End-to-End 3-Agent + PINN-UNet++ + Hankel fb-DMD + IIIT-H ilocr.iiit.ac.in Integration
"""

import os
import sys
import json
import time
import base64
import unittest
from concurrent.futures import ThreadPoolExecutor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from fastapi.testclient import TestClient
import app as backend_app
from self_healing.dynamic_pipeline import DynamicTrafficController


class TestRealtimeWebsiteSelfHealing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(backend_app.app)

    def setUp(self):
        backend_app.traffic_controller.reset_client_limits()

    def test_01_website_and_telemetry_endpoints(self):
        r_html = self.client.get("/")
        self.assertEqual(r_html.status_code, 200)
        self.assertIn("PINN-Infused UNet++", r_html.text)
        self.assertIn("ilocr.iiit.ac.in", r_html.text)
        self.assertIn("fetchWithSelfHealing", r_html.text)
        self.assertIn("X-Self-Healing-Active", r_html.headers)

        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        h_json = r_health.json()
        self.assertEqual(h_json["status"], "healthy")
        self.assertIn("traffic_control", h_json)

        r_traffic = self.client.get("/api/traffic/status")
        self.assertEqual(r_traffic.status_code, 200)
        self.assertEqual(r_traffic.json()["status"], "active")

        r_ilocr = self.client.get("/api/datasets/ilocr")
        self.assertEqual(r_ilocr.status_code, 200)
        ilocr_json = r_ilocr.json()
        self.assertGreaterEqual(len(ilocr_json["catalog"]), 30)
        self.assertEqual(ilocr_json["status"]["status"], "ACTIVE")

    def test_02_realtime_website_problem_self_healing(self):
        # 1. Malformed raw JSON
        r_bad_json = self.client.post(
            "/api/pipeline/run",
            data="{broken_json: [",
            headers={"Content-Type": "application/json", "X-Client-ID": "heal_test_1"},
        )
        self.assertEqual(r_bad_json.status_code, 200)
        body1 = r_bad_json.json()
        self.assertIn("final_report", body1)
        self.assertTrue(any("JSON" in a for a in body1["self_healing_telemetry"]["healed_actions"]))

        # 2. Corrupt base64 image + empty text
        r_corrupt_b64 = self.client.post(
            "/api/pipeline/run",
            json={"source_language": "", "input_text": "", "image_b64": "data:image/png;base64,!!!NOT_BASE64!!!"},
            headers={"X-Client-ID": "heal_test_2"},
        )
        self.assertEqual(r_corrupt_b64.status_code, 200)
        body2 = r_corrupt_b64.json()
        actions2 = " ".join(body2["self_healing_telemetry"]["healed_actions"])
        self.assertIn("image_b64", actions2)

        # 3. XSS script tag sanitization inside inscription input
        r_xss = self.client.post(
            "/api/pipeline/run",
            json={"source_language": "Sanskrit", "input_text": "<script>alert('xss')</script>सत्यमेव ___"},
            headers={"X-Client-ID": "heal_test_3"},
        )
        self.assertEqual(r_xss.status_code, 200)
        body3 = r_xss.json()
        self.assertNotIn("<script>", body3["final_report"]["reconstructed_clean_script"])
        self.assertTrue(any("<script>" in a for a in body3["self_healing_telemetry"]["healed_actions"]))

    def test_03_pinn_unetpp_corrupted_image_and_dmd_end_to_end(self):
        corrupted_img = os.path.join(PROJECT_ROOT, "test_manuscript_corrupted.png")
        self.assertTrue(os.path.exists(corrupted_img))
        with open(corrupted_img, "rb") as f:
            b64_img = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")

        r = self.client.post(
            "/api/pipeline/run",
            json={
                "source_language": "Sanskrit",
                "input_text": "कर्मण्येवाधिकारस्ते ___ फलेषु कदाचन",
                "image_b64": b64_img,
            },
            headers={"X-Client-ID": "pinn_dmd_test"},
        )
        self.assertEqual(r.status_code, 200)
        data = r.json()
        pinn_rec = data["agent_1_perception"]["pinn_unetpp_analysis"]["pinn_unetpp_recovery"]
        self.assertGreater(pinn_rec["corrupted_pixels_recovered"], 0)
        self.assertIsNotNone(data["final_report"]["reconstructed_handwritten_image"]["reconstructed_image_b64"])
        self.assertIn("मा", data["final_report"]["reconstructed_clean_script"])

    def test_04_dynamic_traffic_control_rate_limiting_and_concurrency(self):
        # Burst from a noisy client beyond burst_capacity=25 on a fast non-exempt endpoint -> triggers HTTP 429 cleanly
        statuses = []
        for _ in range(32):
            resp = self.client.get(
                "/api/rag/search?query=satyameva",
                headers={"X-Client-ID": "flood_attacker"},
            )
            statuses.append(resp.status_code)

        self.assertIn(429, statuses, "Expected traffic controller to rate-limit flood client with HTTP 429.")
        self.assertEqual(statuses[0], 200)

        # Legitimate isolated user + health check remain unaffected
        r_legit = self.client.post(
            "/api/pipeline/run",
            json={"source_language": "Hindi", "input_text": "साधारणतः सम्भव नहीं था"},
            headers={"X-Client-ID": "legitimate_scholar"},
        )
        self.assertEqual(r_legit.status_code, 200)
        self.assertEqual(self.client.get("/api/health").status_code, 200)

        # Concurrent execution under simultaneous users
        def _worker(idx: int):
            return self.client.post(
                "/api/pipeline/run",
                json={"source_language": "Hindi", "input_text": "गूगल ट्रांसलेट"},
                headers={"X-Client-ID": f"concurrent_user_{idx}"},
            ).status_code

        with ThreadPoolExecutor(max_workers=6) as pool:
            conc_codes = list(pool.map(_worker, range(6)))
        self.assertTrue(all(code == 200 for code in conc_codes), f"Concurrent statuses: {conc_codes}")

    def test_06_unseen_sentences_optical_ocr_and_live_benchmark(self):
        # 1. Unseen English sentence NOT in any dataset -> clean Sanskrit translation + dynamic validation matrix
        r_unseen_en = self.client.post(
            "/api/pipeline/run",
            json={"source_language": "auto", "input_text": "The sun rises in the east"},
            headers={"X-Client-ID": "unseen_en_client"},
        )
        self.assertEqual(r_unseen_en.status_code, 200)
        d_en = r_unseen_en.json()
        rep_en = d_en["final_report"]
        self.assertEqual(rep_en["reconstructed_clean_script"], "The sun rises in the east")
        self.assertIn("सूर्यः", rep_en["sanskrit_translation"])
        self.assertGreaterEqual(rep_en["evaluation_matrix"]["composite_quality_score"], 0.85)

        # 2. Unseen Hindi sentence NOT in dataset -> clean preservation & Sanskrit translation
        r_unseen_hi = self.client.post(
            "/api/pipeline/run",
            json={"source_language": "Hindi", "input_text": "मेरा मित्र अच्छा है"},
            headers={"X-Client-ID": "unseen_hi_client"},
        )
        self.assertEqual(r_unseen_hi.status_code, 200)
        d_hi = r_unseen_hi.json()
        self.assertIn("मित्रम्", d_hi["final_report"]["sanskrit_translation"])
        self.assertGreaterEqual(d_hi["final_report"]["evaluation_matrix"]["cosine_similarity"], 0.90)

        # 3. Unseen OCR image with NO typed text -> PINN-UNet++ heals pixels + RapidOCR extracts real words
        corrupted_img = os.path.join(PROJECT_ROOT, "test_manuscript_corrupted.png")
        with open(corrupted_img, "rb") as f:
            b64_img = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
        r_ocr_only = self.client.post(
            "/api/pipeline/run",
            json={"source_language": "auto", "input_text": "", "image_b64": b64_img},
            headers={"X-Client-ID": "unseen_ocr_client"},
        )
        self.assertEqual(r_ocr_only.status_code, 200)
        d_ocr = r_ocr_only.json()
        opt_txt = (d_ocr["agent_1_perception"]["pinn_unetpp_analysis"]["optical_pixel_ocr"].get("optical_ocr_text") or "").lower()
        self.assertIn("thank", opt_txt)

        # 4. Live multi-case benchmark endpoint
        r_bench = self.client.post("/api/evaluation/benchmark", headers={"X-Client-ID": "bench_client"})
        self.assertEqual(r_bench.status_code, 200)
        b_json = r_bench.json()
        self.assertEqual(b_json["status"], "success")
        self.assertGreaterEqual(len(b_json["cases"]), 6)
        self.assertIsNotNone(b_json["ocr_benchmark"])

    def test_05_circuit_breaker_trip_and_self_recovery(self):
        tc = DynamicTrafficController(circuit_failure_threshold=3, circuit_cooldown_sec=0.15)
        self.assertEqual(tc.check_circuit("ocr")["state"], "CLOSED")
        for _ in range(3):
            tc.record_circuit_outcome("ocr", success=False)
        self.assertEqual(tc.check_circuit("ocr")["state"], "OPEN")
        self.assertFalse(tc.check_circuit("ocr")["allow_primary"])

        time.sleep(0.20)
        probe = tc.check_circuit("ocr")
        self.assertEqual(probe["state"], "HALF_OPEN")
        self.assertTrue(probe["allow_primary"])

        tc.record_circuit_outcome("ocr", success=True)
        self.assertEqual(tc.check_circuit("ocr")["state"], "CLOSED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
