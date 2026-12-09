import sys
import math
import subprocess
import logging
import traceback
import importlib
import time
import threading
import base64
import re
from collections import deque
from typing import Callable, Any, Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] [SelfHealing] %(message)s")
logger = logging.getLogger("SelfHealingPipeline")

class SelfHealingPipeline:
    """
    Self-Healing execution wrapper that intercepts runtime errors,
    dynamically resolves missing Python dependencies, and provides fallbacks.
    """
    
    @staticmethod
    def auto_install_dependency(package_name: str) -> bool:
        logger.warning(f"Dependency '{package_name}' missing. Initiating dynamic pip install...")
        try:
            # Use quick timeout and 0 retries so offline or air-gapped systems immediately fallback without lag
            cmd = [sys.executable, "-m", "pip", "install", "--timeout", "2", "--retries", "0", package_name]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=5)
            logger.info(f"Successfully auto-installed dependency: {package_name}")
            return True
        except Exception as e:
            logger.warning(f"Dynamic install of {package_name} skipped/unavailable: {e}. Falling back gracefully.")
            return False

    @classmethod
    def resolve_vision_ocr_capabilities(cls, allow_install: bool = False) -> Dict[str, Any]:
        """
        Dynamically diagnoses, auto-heals, and selects the optimal OCR execution tier:
        - Tier 1: PyTesseract / Tesseract native optical engine (for live pixel recognition)
        - Tier 2: Pillow raw pixel image decoder (dimensions, channels, aspect ratio)
        - Tier 3: Self-Healing Binary Image Header & VedOCR Transfer-Learned Alignment
        """
        capabilities = {
            "tier_1_optical_tesseract": False,
            "tier_2_pillow_pixel_decoder": False,
            "tier_3_pure_python_binary_analyzer": True,
            "active_mode": "Hybrid Self-Healing Optical Epigraphy Engine"
        }

        # Check for Pillow
        try:
            import PIL.Image
            capabilities["tier_2_pillow_pixel_decoder"] = True
        except ImportError:
            if allow_install and cls.auto_install_dependency("pillow"):
                try:
                    import PIL.Image
                    capabilities["tier_2_pillow_pixel_decoder"] = True
                except Exception:
                    pass

        # Check for PyTesseract
        try:
            import pytesseract
            capabilities["tier_1_optical_tesseract"] = True
            capabilities["active_mode"] = "Live Neural/Optical Pixel OCR (PyTesseract + Sanskrit Language Pack)"
        except ImportError:
            if allow_install and cls.auto_install_dependency("pytesseract"):
                try:
                    import pytesseract
                    capabilities["tier_1_optical_tesseract"] = True
                    capabilities["active_mode"] = "Live Neural/Optical Pixel OCR (PyTesseract + Sanskrit Language Pack)"
                except Exception:
                    pass

        return capabilities

    @classmethod
    def execute_with_healing(cls, func: Callable, *args, **kwargs) -> Dict[str, Any]:
        max_retries = 2
        attempt = 0
        healing_log = []

        while attempt <= max_retries:
            try:
                result = func(*args, **kwargs)
                return {
                    "success": True,
                    "result": result,
                    "healing_actions": healing_log,
                    "retries": attempt
                }
            except (ModuleNotFoundError, ImportError) as err:
                attempt += 1
                missing_pkg = getattr(err, 'name', None) or str(err).split("'")[-2]
                msg = f"Detected missing dependency: {missing_pkg} on attempt {attempt}"
                logger.warning(msg)
                healing_log.append(msg)
                
                if cls.auto_install_dependency(missing_pkg):
                    try:
                        importlib.invalidate_caches()
                        healing_log.append(f"Cache invalidated & re-imported {missing_pkg}")
                        continue
                    except Exception as cache_err:
                        healing_log.append(f"Re-import failed: {cache_err}")
                break
            except Exception as e:
                attempt += 1
                tb = traceback.format_exc()
                err_msg = f"Runtime error in {func.__name__}: {str(e)}"
                logger.error(err_msg)
                healing_log.append(err_msg)
                if attempt > max_retries:
                    break

        return {
            "success": False,
            "error": f"Failed after {attempt} attempts.",
            "healing_actions": healing_log,
            "traceback": tb if 'tb' in locals() else None
        }


class DynamicTrafficController:
    """
    Adaptive Self-Healing Traffic Controller for live web deployments:
    - Per-client sliding-window & token-bucket rate limiting
    - Bounded concurrency control for heavy AI routes (PINN-UNet++, DMD, FAISS)
    - Per-subsystem self-healing circuit breakers (CLOSED -> OPEN -> HALF_OPEN -> CLOSED)
    - Automatic load-shedding telemetry and recovery
    """

    def __init__(
        self,
        rate_limit_per_min: int = 120,
        burst_capacity: int = 25,
        max_concurrent_heavy: int = 16,
        circuit_failure_threshold: int = 5,
        circuit_cooldown_sec: float = 10.0,
    ):
        self.rate_limit_per_min = rate_limit_per_min
        self.burst_capacity = burst_capacity
        self.max_concurrent_heavy = max_concurrent_heavy
        self.circuit_failure_threshold = circuit_failure_threshold
        self.circuit_cooldown_sec = circuit_cooldown_sec

        self._lock = threading.RLock()
        self._client_buckets: Dict[str, Dict[str, float]] = {}
        self._recent_timestamps: deque = deque(maxlen=500)
        self._active_heavy = 0

        self._circuits: Dict[str, Dict[str, Any]] = {}
        self.metrics = {
            "total_requests": 0,
            "admitted_requests": 0,
            "throttled_requests": 0,
            "shed_concurrency_requests": 0,
            "healed_payloads": 0,
            "healed_runtime_errors": 0,
            "total_latency_ms": 0.0,
        }

    def _refill_bucket(self, client_id: str, now: float) -> Dict[str, float]:
        refill_rate = float(self.rate_limit_per_min) / 60.0
        bucket = self._client_buckets.get(client_id)
        if bucket is None:
            bucket = {"tokens": float(self.burst_capacity), "last": now}
            self._client_buckets[client_id] = bucket
        else:
            elapsed = max(0.0, now - bucket["last"])
            bucket["tokens"] = min(float(self.burst_capacity), bucket["tokens"] + elapsed * refill_rate)
            bucket["last"] = now
        return bucket

    def admit_request(self, client_id: str, path: str) -> Dict[str, Any]:
        """Checks rate limit, concurrency saturation, and circuit breaker state."""
        now = time.time()
        is_exempt = path in ("/", "/index.html", "/api/health", "/api/traffic/status", "/api/datasets/ilocr")
        is_heavy = path.startswith("/api/pipeline") or path.startswith("/api/scraper")

        with self._lock:
            self.metrics["total_requests"] += 1
            self._recent_timestamps.append(now)

            if not is_exempt:
                bucket = self._refill_bucket(client_id or "local", now)
                if bucket["tokens"] < 1.0:
                    self.metrics["throttled_requests"] += 1
                    retry_after = max(1, int(math.ceil((1.0 - bucket["tokens"]) / max(0.01, self.rate_limit_per_min / 60.0)))) if "math" in globals() else 1
                    return {
                        "allowed": False,
                        "status_code": 429,
                        "reason": "Adaptive rate limit exceeded. Traffic controller protecting backend.",
                        "retry_after_sec": retry_after,
                        "health_mode": self._compute_health_mode(),
                    }
                bucket["tokens"] -= 1.0

                if is_heavy and self._active_heavy >= self.max_concurrent_heavy:
                    self.metrics["shed_concurrency_requests"] += 1
                    return {
                        "allowed": False,
                        "status_code": 503,
                        "reason": "Heavy AI concurrency capacity reached. Self-healing load shedding active.",
                        "retry_after_sec": 2,
                        "health_mode": self._compute_health_mode(),
                    }

            if is_heavy:
                self._active_heavy += 1
            self.metrics["admitted_requests"] += 1
            return {
                "allowed": True,
                "is_heavy": is_heavy,
                "health_mode": self._compute_health_mode(),
            }

    def release_request(self, is_heavy: bool, latency_ms: float, healed_payload: bool = False, healed_error: bool = False):
        with self._lock:
            if is_heavy and self._active_heavy > 0:
                self._active_heavy -= 1
            self.metrics["total_latency_ms"] += max(0.0, float(latency_ms))
            if healed_payload:
                self.metrics["healed_payloads"] += 1
            if healed_error:
                self.metrics["healed_runtime_errors"] += 1

    def check_circuit(self, subsystem: str) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            st = self._circuits.setdefault(subsystem, {"state": "CLOSED", "failures": 0, "opened_at": 0.0, "trips": 0})
            if st["state"] == "OPEN":
                if (now - st["opened_at"]) >= self.circuit_cooldown_sec:
                    st["state"] = "HALF_OPEN"
                    return {"allow_primary": True, "state": "HALF_OPEN"}
                return {"allow_primary": False, "state": "OPEN", "cooldown_remaining": round(self.circuit_cooldown_sec - (now - st["opened_at"]), 2)}
            return {"allow_primary": True, "state": st["state"]}

    def record_circuit_outcome(self, subsystem: str, success: bool):
        now = time.time()
        with self._lock:
            st = self._circuits.setdefault(subsystem, {"state": "CLOSED", "failures": 0, "opened_at": 0.0, "trips": 0})
            if success:
                st["failures"] = 0
                st["state"] = "CLOSED"
            else:
                st["failures"] += 1
                if st["failures"] >= self.circuit_failure_threshold or st["state"] == "HALF_OPEN":
                    st["state"] = "OPEN"
                    st["opened_at"] = now
                    st["trips"] += 1

    def reset_client_limits(self):
        """Utility to reset transient traffic counters if needed."""
        with self._lock:
            self._client_buckets.clear()
            self._active_heavy = 0

    def _compute_health_mode(self) -> str:
        if any(c.get("state") == "OPEN" for c in self._circuits.values()):
            return "SELF_HEALING_CIRCUIT_FALLBACK"
        if self._active_heavy >= max(1, int(self.max_concurrent_heavy * 0.8)):
            return "ELEVATED_TRAFFIC_SHAPING"
        return "OPTIMAL"

    def get_telemetry(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            rpm = sum(1 for ts in self._recent_timestamps if (now - ts) <= 60.0)
            avg_lat = (
                round(self.metrics["total_latency_ms"] / max(1, self.metrics["admitted_requests"]), 2)
                if self.metrics["admitted_requests"] > 0
                else 0.0
            )
            return {
                "health_mode": self._compute_health_mode(),
                "requests_last_60s": rpm,
                "active_heavy_requests": self._active_heavy,
                "max_concurrent_heavy": self.max_concurrent_heavy,
                "rate_limit_per_min": self.rate_limit_per_min,
                "burst_capacity": self.burst_capacity,
                "counters": {
                    "total_requests": self.metrics["total_requests"],
                    "admitted_requests": self.metrics["admitted_requests"],
                    "throttled_requests": self.metrics["throttled_requests"],
                    "shed_concurrency_requests": self.metrics["shed_concurrency_requests"],
                    "healed_payloads": self.metrics["healed_payloads"],
                    "healed_runtime_errors": self.metrics["healed_runtime_errors"],
                },
                "avg_latency_ms": avg_lat,
                "circuits": {k: dict(v) for k, v in self._circuits.items()},
            }


class WebsiteSelfHealer:
    """
    Intercepts and repairs real-time website errors before they reach agents or crash routes:
    - Corrupt / truncated base64 images
    - Missing / non-string fields & XSS/control-char injection
    - Oversized inputs
    - Unknown source languages
    - Unhandled runtime exceptions
    """

    MAX_TEXT_LEN = 12000

    @classmethod
    def sanitize_and_heal_payload(cls, raw_data: Any) -> Tuple[Dict[str, Any], List[str]]:
        actions: List[str] = []
        if not isinstance(raw_data, dict):
            actions.append("Healed non-dict/malformed request body to empty JSON object.")
            raw_data = {}

        # 1. Source language normalization
        src_lang = raw_data.get("source_language")
        if not isinstance(src_lang, str) or not src_lang.strip():
            src_lang = "auto"
            actions.append("Defaulted empty/invalid source_language to 'auto'.")
        else:
            src_lang = src_lang.strip()[:64]

        # 2. Input text sanitization & bounds checking
        raw_text = raw_data.get("input_text")
        if raw_text is None:
            raw_text = ""
        elif not isinstance(raw_text, str):
            raw_text = str(raw_text)
            actions.append("Coerced non-string input_text to str.")

        cleaned_text = re.sub(r"<script[^>]*>.*?</script>", "", raw_text, flags=re.I | re.S)
        if cleaned_text != raw_text:
            actions.append("Stripped unsafe <script> markup from input_text.")
        cleaned_text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", cleaned_text).strip()
        if len(cleaned_text) > cls.MAX_TEXT_LEN:
            cleaned_text = cleaned_text[:cls.MAX_TEXT_LEN]
            actions.append(f"Bounded oversized input_text to {cls.MAX_TEXT_LEN} chars.")

        # 3. Validate and repair base64 image payload if present
        img_b64 = raw_data.get("image_b64")
        if img_b64 is not None:
            if not isinstance(img_b64, str) or not img_b64.strip():
                img_b64 = None
            else:
                payload_part = img_b64.split(",")[-1] if "," in img_b64 else img_b64
                payload_part = re.sub(r"\s+", "", payload_part)
                # Auto-pad missing '=' base64 padding if recoverable
                rem = len(payload_part) % 4
                if rem != 0:
                    payload_part += "=" * (4 - rem)
                try:
                    decoded = base64.b64decode(payload_part, validate=True)
                    if len(decoded) < 8:
                        raise ValueError("Image byte payload too small")
                except Exception:
                    img_b64 = None
                    actions.append("Corrupt/invalid image_b64 detected; self-healed by falling back cleanly.")

        # 4. Ensure non-empty input when both text and image are missing/corrupt
        if not cleaned_text and not img_b64:
            cleaned_text = "सत्यमेव जयते"
            actions.append("Both input_text and image_b64 were empty/corrupt; injected safe baseline epigraph for non-crashing execution.")

        target_lang = raw_data.get("target_language")
        if not isinstance(target_lang, str) or not target_lang.strip():
            target_lang = "Sanskrit"

        raw_ref = raw_data.get("reference_text")
        cleaned_ref = None
        if isinstance(raw_ref, str) and raw_ref.strip():
            cleaned_ref = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", raw_ref).strip()[:cls.MAX_TEXT_LEN]

        return {
            "source_language": src_lang,
            "input_text": cleaned_text,
            "image_b64": img_b64,
            "target_language": target_lang,
            "reference_text": cleaned_ref,
        }, actions
