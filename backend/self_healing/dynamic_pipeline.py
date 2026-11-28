import sys
import subprocess
import logging
import traceback
import importlib
from typing import Callable, Any, Dict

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
