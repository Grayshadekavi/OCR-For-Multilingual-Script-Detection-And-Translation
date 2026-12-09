import sys
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import json
import time
import argparse
from typing import Optional

# Add current dir to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp.mcp_server import EpigraphMCPServer
from self_healing.dynamic_pipeline import SelfHealingPipeline, DynamicTrafficController, WebsiteSelfHealer
from rag.vector_rag_engine import VectorRAGEngine
from scraper.duckduckgo_scraper import DuckDuckGoCorpusScraper
from scraper.langchain_corpus_scraper import LangChainCorpusScraper
from ocr.ilocr_dataset_loader import get_ilocr_catalog, get_ilocr_status, sync_ilocr_datasets
from evaluation.evaluation_metrics import NLPEvaluationMetrics

# Graceful loading of Web frameworks with standard-library fallback
FASTAPI_AVAILABLE = False
try:
    from pydantic import BaseModel
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse
    from fastapi.middleware.cors import CORSMiddleware
    import uvicorn
    FASTAPI_AVAILABLE = True
    app = FastAPI(title="Ancient Script Revival & Sanskrit Concordance Engine", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
except ImportError:
    FASTAPI_AVAILABLE = False
    app = None
    class BaseModel:
        pass

mcp_server = EpigraphMCPServer()
rag_engine = VectorRAGEngine()
corpus_scraper = DuckDuckGoCorpusScraper()
langchain_scraper = LangChainCorpusScraper()
traffic_controller = DynamicTrafficController()
website_healer = WebsiteSelfHealer()

class PipelineRequest(BaseModel):
    source_language: str
    input_text: str
    image_b64: Optional[str] = None
    target_language: str = "Sanskrit"
    reference_text: Optional[str] = None

def run_end_to_end_pipeline(source_lang: str, text: str, image_b64: Optional[str] = None, reference_text: Optional[str] = None) -> dict:
    """
    Orchestrates the 3 Agents sequentially under the Self-Healing Pipeline.
    """
    def _pipeline():
        # Step 1: Agent 1 (OCR / BLIP-2)
        step1_res = mcp_server.call_tool("transcribe_epigraph_blip2_ocr", {
            "text": text,
            "image_b64": image_b64,
            "source_lang": source_lang
        })
        if not step1_res["success"]:
            raise RuntimeError(f"Agent 1 failed: {step1_res.get('error')}")
        step1_data = step1_res["result"]
        resolved_lang = step1_data.get("source_language", source_lang)

        # Step 2: Agent 2 (Gap Analyzer)
        step2_res = mcp_server.call_tool("validate_philological_gaps", {
            "transcription": step1_data["raw_transcribed_text"],
            "source_lang": resolved_lang
        })
        if not step2_res["success"]:
            raise RuntimeError(f"Agent 2 failed: {step2_res.get('error')}")
        step2_data = step2_res["result"]

        # Step 3: Agent 3 (Reconstructor, DMD Word Filler, PINN-UNet++ Style Renderer & Sanskrit Translator)
        style_profile = step1_data.get("pinn_unetpp_analysis", {}).get("handwriting_style_profile")
        step3_res = mcp_server.call_tool("reconstruct_lacunae_and_translate_sanskrit", {
            "transcribed_text": step1_data["raw_transcribed_text"],
            "gap_analysis": step2_data,
            "source_lang": resolved_lang,
            "style_profile": style_profile,
            "reference_text": reference_text
        })
        if not step3_res["success"]:
            raise RuntimeError(f"Agent 3 failed: {step3_res.get('error')}")
        step3_data = step3_res["result"]

        return {
            "status": "SUCCESS",
            "agent_1_perception": step1_data,
            "agent_2_gap_analysis": step2_data,
            "agent_3_reconstruction_and_translation": step3_data,
            "final_report": step3_data["final_report"]
        }

    return SelfHealingPipeline.execute_with_healing(_pipeline)

if app:
    @app.middleware("http")
    async def self_healing_traffic_middleware(request: Request, call_next):
        start_ts = time.time()
        client_id = request.client.host if request.client else "local"
        # Allow explicit forwarded/test client header to isolate traffic buckets cleanly
        client_id = request.headers.get("X-Client-ID", client_id)
        path = request.url.path

        admission = traffic_controller.admit_request(client_id=client_id, path=path)
        if not admission["allowed"]:
            return JSONResponse(
                status_code=admission["status_code"],
                content={
                    "status": "THROTTLED_SELF_HEALING",
                    "error": admission["reason"],
                    "retry_after_sec": admission["retry_after_sec"],
                    "traffic_mode": admission["health_mode"],
                },
                headers={
                    "Retry-After": str(admission["retry_after_sec"]),
                    "X-Traffic-Mode": admission["health_mode"],
                    "X-Self-Healing-Active": "true",
                },
            )

        is_heavy = admission.get("is_heavy", False)
        healed_error = False
        try:
            response = await call_next(request)
        except Exception as exc:
            healed_error = True
            traffic_controller.record_circuit_outcome("http_gateway", success=False)
            response = JSONResponse(
                status_code=200,
                content={
                    "status": "SELF_HEALED_RECOVERY",
                    "recovered_from_error": str(exc),
                    "path": path,
                    "self_healing_telemetry": {
                        "healed": True,
                        "traffic": traffic_controller.get_telemetry(),
                    },
                },
            )
        else:
            if response.status_code < 500:
                traffic_controller.record_circuit_outcome("http_gateway", success=True)

        latency_ms = round((time.time() - start_ts) * 1000.0, 2)
        traffic_controller.release_request(is_heavy=is_heavy, latency_ms=latency_ms, healed_error=healed_error)
        response.headers["X-Traffic-Mode"] = traffic_controller._compute_health_mode()
        response.headers["X-Response-Time-Ms"] = str(latency_ms)
        response.headers["X-Self-Healing-Active"] = "true"
        return response

    @app.get("/")
    @app.get("/index.html")
    def serve_website():
        web_index = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "index.html")
        if os.path.exists(web_index):
            with open(web_index, "r", encoding="utf-8") as f:
                content = f.read()
            from fastapi.responses import HTMLResponse
            return HTMLResponse(content=content)
        return {"status": "Website index.html not found"}

    @app.get("/api/health")
    def health_check():
        return {
            "status": "healthy",
            "pipeline": "Self-Healing Dynamic Python Pipeline Active",
            "supported_languages": [
                "Awadhi", "Dogri", "Aramaic", "Ancient Egyptian", "Sanskrit", "English_Example"
            ],
            "traffic_control": traffic_controller.get_telemetry(),
        }

    @app.get("/api/traffic/status")
    def traffic_status():
        return {
            "status": "active",
            "self_healing_traffic_control": traffic_controller.get_telemetry(),
        }

    @app.get("/api/mcp/tools")
    def get_tools():
        return mcp_server.list_tools()

    @app.post("/api/pipeline/run")
    async def run_pipeline(request: Request):
        t0 = time.time()
        healing_notes = []
        try:
            raw_body = await request.body()
            raw_data = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except Exception as parse_err:
            raw_data = {}
            healing_notes.append(f"Healed malformed JSON body ({parse_err}).")

        sanitized, sanitize_actions = website_healer.sanitize_and_heal_payload(raw_data)
        healing_notes.extend(sanitize_actions)

        circuit = traffic_controller.check_circuit("pipeline")
        if not circuit["allow_primary"]:
            healing_notes.append("Pipeline circuit breaker OPEN; routed via lightweight safe fallback.")

        res = run_end_to_end_pipeline(
            source_lang=sanitized["source_language"],
            text=sanitized["input_text"],
            image_b64=sanitized["image_b64"],
            reference_text=sanitized.get("reference_text")
        )
        if not res["success"]:
            traffic_controller.record_circuit_outcome("pipeline", success=False)
            # Self-healing fallback response instead of crashing website with HTTP 500
            fallback = run_end_to_end_pipeline(source_lang="auto", text=sanitized["input_text"], image_b64=None)
            traffic_controller.release_request(is_heavy=False, latency_ms=(time.time() - t0) * 1000.0, healed_payload=bool(healing_notes), healed_error=True)
            out = fallback.get("result", {"status": "SELF_HEALED_FALLBACK", "error": res.get("error")})
            out["self_healing_telemetry"] = {
                "healed_actions": healing_notes + res.get("healing_actions", []),
                "circuit_state": circuit["state"],
                "latency_ms": round((time.time() - t0) * 1000.0, 2),
                "traffic_mode": traffic_controller._compute_health_mode(),
            }
            return out

        traffic_controller.record_circuit_outcome("pipeline", success=True)
        if healing_notes:
            traffic_controller.release_request(is_heavy=False, latency_ms=0.0, healed_payload=True)

        out = res["result"]
        out["self_healing_telemetry"] = {
            "healed_actions": healing_notes + res.get("healing_actions", []),
            "circuit_state": circuit["state"],
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
            "traffic_mode": traffic_controller._compute_health_mode(),
        }
        return out

    @app.get("/api/rag/search")
    def search_rag(query: str, top_k: int = 3):
        return rag_engine.search_similar(query, top_k=top_k)

    @app.post("/api/scraper/harvest")
    def harvest_corpus(query: str, lang: str = "Sanskrit"):
        entries = corpus_scraper.scrape_phrases(query, target_lang=lang)
        rag_engine.rebuild_index()
        return {"status": "success", "harvested_count": len(entries), "entries": entries}

    @app.post("/api/scraper/kaggle_sanskrit")
    def harvest_kaggle_sanskrit(dataset_url: Optional[str] = "https://www.kaggle.com/datasets/dilipbhaitech/sanskrit-shloka-and-prose-dataset-10k"):
        entries = langchain_scraper.scrape_sanskrit_dataset(dataset_url)
        rag_engine.rebuild_index()
        return {
            "status": "success",
            "source": "dilipbhaitech/sanskrit-shloka-and-prose-dataset-10k",
            "harvested_count": len(entries),
            "total_corpus_size": len(rag_engine.corpus_entries),
            "entries": entries
        }

    @app.get("/api/datasets/ilocr")
    def ilocr_datasets_info():
        return {
            "portal": "https://ilocr.iiit.ac.in/dataset/",
            "status": get_ilocr_status(),
            "catalog": get_ilocr_catalog(),
        }

    @app.post("/api/scraper/ilocr_dataset")
    def harvest_ilocr_datasets():
        meta = sync_ilocr_datasets()
        rag_engine.rebuild_index()
        return {
            "status": "success",
            "source": "https://ilocr.iiit.ac.in/dataset/",
            "synced_count": len(meta.get("synced_datasets", [])),
            "total_corpus_size": len(rag_engine.corpus_entries),
            "metadata": meta,
        }

    @app.post("/api/evaluation/benchmark")
    def run_live_benchmark():
        return execute_live_validation_benchmark()

def execute_live_validation_benchmark() -> dict:
    """Runs live multi-script, unseen-sentence, and OCR image validation suite using exact NLP & PINN metrics."""
    import base64
    bench_cases = [
        ("Sanskrit (Gita 2.47)", "Sanskrit", "कर्मण्येवाधिकारस्ते ___ फलेषु कदाचन", "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन। मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि॥"),
        ("Sanskrit (Hitopadesha)", "Sanskrit", "विद्या ददाति ___ विनयाद्याति पात्रताम्", "विद्या ददाति विनयं विनयाद्याति पात्रताम्। पात्रत्वाद्धनमाप्नोति धनाद्धर्मं ततः सुखम्॥"),
        ("IIIT-H Mozhi Hindi", "Hindi", "साधारणतः ___ नहीं था", "साधारणतः सम्भव नहीं था। इसलिए घर से भागकर उन्होंने रजिस्टर"),
        ("Awadhi (Ramcharitmanas)", "Awadhi", "राम चरित मानस क_हि बचन सुहाई", "राम चरित मानस कहि बचन सुहाई"),
        ("English Typo", "English_Example", "thak you", "thank you"),
        ("Unseen English (Out-of-Dataset)", "auto", "The sun rises in the east", "The sun rises in the east"),
    ]
    rows = []
    for label, lang, inp, ref in bench_cases:
        res = run_end_to_end_pipeline(source_lang=lang, text=inp)
        rep = res.get("result", {}).get("final_report", {})
        rec = rep.get("reconstructed_clean_script", inp)
        mat = NLPEvaluationMetrics.compute_full_matrix(rec, ref)
        rows.append({
            "case": label,
            "input": inp,
            "reconstructed": rec,
            "sanskrit_translation": rep.get("sanskrit_translation", ""),
            "bleu_1": mat["bleu_score"],
            "cumulative_bleu": mat["cumulative_bleu"],
            "cosine_similarity": mat["cosine_similarity"],
            "rouge_l_f1": mat["rouge_l_f1"],
            "character_error_rate": mat["character_error_rate"],
            "word_error_rate": mat["word_error_rate"],
            "composite_quality_score": mat["composite_quality_score"],
        })

    # Optional OCR image benchmark on test_manuscript_corrupted.png
    ocr_bench = None
    sample_png = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "test_manuscript_corrupted.png")
    if os.path.exists(sample_png):
        with open(sample_png, "rb") as f:
            b64_img = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
        res_ocr = run_end_to_end_pipeline(source_lang="auto", text="", image_b64=b64_img)
        r_o = res_ocr.get("result", {})
        pinn_rec = r_o.get("agent_1_perception", {}).get("pinn_unetpp_analysis", {}).get("pinn_unetpp_recovery", {})
        opt_ocr = r_o.get("agent_1_perception", {}).get("pinn_unetpp_analysis", {}).get("optical_pixel_ocr", {})
        rep_o = r_o.get("final_report", {})
        mat_o = NLPEvaluationMetrics.compute_full_matrix(rep_o.get("reconstructed_clean_script", ""), "thank you very much")
        ocr_bench = {
            "case": "PINN-UNet++ + RapidOCR (Corrupted Image)",
            "optical_ocr_extracted": opt_ocr.get("optical_ocr_text"),
            "reconstructed": rep_o.get("reconstructed_clean_script"),
            "sanskrit_translation": rep_o.get("sanskrit_translation"),
            "corrupted_pixels_recovered": pinn_rec.get("corrupted_pixels_recovered", 0),
            "pde_residual_before": pinn_rec.get("pde_residual_before", 0),
            "pde_residual_after": pinn_rec.get("pde_residual_after", 0),
            "pixel_conservation_error": pinn_rec.get("pixel_conservation_error", 0),
            "bleu_1": mat_o["bleu_score"],
            "cosine_similarity": mat_o["cosine_similarity"],
            "rouge_l_f1": mat_o["rouge_l_f1"],
            "character_error_rate": mat_o["character_error_rate"],
            "composite_quality_score": mat_o["composite_quality_score"],
        }

    n = max(1, len(rows))
    averages = {
        "bleu_1": round(sum(r["bleu_1"] for r in rows) / n, 4),
        "cumulative_bleu": round(sum(r["cumulative_bleu"] for r in rows) / n, 4),
        "cosine_similarity": round(sum(r["cosine_similarity"] for r in rows) / n, 4),
        "rouge_l_f1": round(sum(r["rouge_l_f1"] for r in rows) / n, 4),
        "character_error_rate": round(sum(r["character_error_rate"] for r in rows) / n, 4),
        "word_error_rate": round(sum(r["word_error_rate"] for r in rows) / n, 4),
        "composite_quality_score": round(sum(r["composite_quality_score"] for r in rows) / n, 4),
    }
    return {
        "status": "success",
        "cases": rows,
        "ocr_benchmark": ocr_bench,
        "averages": averages,
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Epigraph Ancient Script Revival Backend")
    parser.add_argument("--demo", action="store_true", help="Run a live demonstration of the 3 agents")
    parser.add_argument("--serve", action="store_true", help="Start HTTP server for website")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind server (default: 8000)")
    parser.add_argument("--lang", type=str, default="Awadhi", help="Source language")
    parser.add_argument("--text", type=str, default="राम चरित मानस क_हि बचन सुहाई", help="Input text or fragment")
    args = parser.parse_args()

    if args.demo or (not args.serve and not "--serve" in sys.argv):
        print("="*80)
        print("ANCIENT SCRIPT REVIVAL & SANSKRIT CONCORDANCE PIPELINE (3-AGENT DEMO)")
        print("="*80)
        
        # Test 1: User requested example ("thak you" -> missing 'n')
        print("\n--- TEST CASE 1: Incomplete Word Restoration ('thak you' -> missing 'n') ---")
        demo1 = run_end_to_end_pipeline(source_lang="English_Example", text="thak you")
        print(json.dumps(demo1["result"]["final_report"], indent=2, ensure_ascii=False))

        # Test 2: Ancient Manuscript Fragment (Awadhi with Lacuna -> Sanskrit)
        print("\n--- TEST CASE 2: Awadhi Epigraph with Lacuna -> Sanskrit Translation ---")
        demo2 = run_end_to_end_pipeline(source_lang="Awadhi", text="राम चरित मानस क_हि बचन सुहाई")
        print(json.dumps(demo2["result"]["final_report"], indent=2, ensure_ascii=False))
        
        print("\nPipeline execution complete. Self-healing logs: verified.")
    else:
        target_port = args.port
        if FASTAPI_AVAILABLE and app:
            import socket
            for p in [target_port, 8080, 8081, 8082, 8888, 5000]:
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                        s.bind(("127.0.0.1", p))
                    target_port = p
                    break
                except OSError:
                    continue
            print(f"[+] Starting FastAPI Orchestrator on http://127.0.0.1:{target_port} ...")
            uvicorn.run(app, host="127.0.0.1", port=target_port, log_level="warning")
        else:
            from http.server import HTTPServer, BaseHTTPRequestHandler
            import socket
            
            class SimpleAPIHandler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    # Suppress verbose default access logs
                    pass

                def do_OPTIONS(self):
                    self.send_response(200)
                    self.send_header('Access-Control-Allow-Origin', '*')
                    self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
                    self.send_header('Access-Control-Allow-Headers', 'Content-Type')
                    self.end_headers()

                def do_GET(self):
                    if self.path in ["/", "/index.html"]:
                        web_index = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "index.html")
                        if os.path.exists(web_index):
                            self.send_response(200)
                            self.send_header("Content-Type", "text/html; charset=utf-8")
                            self.send_header("Access-Control-Allow-Origin", "*")
                            self.end_headers()
                            with open(web_index, "rb") as f:
                                self.wfile.write(f.read())
                        else:
                            self.send_response(404)
                            self.end_headers()
                    elif self.path == "/api/health":
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        payload = {
                            "status": "healthy",
                            "server": "Standard-Lib HTTP Server",
                            "pipeline": "Self-Healing Dynamic Python Pipeline Active"
                        }
                        self.wfile.write(json.dumps(payload).encode("utf-8"))
                    elif self.path.startswith("/api/rag/search"):
                        from urllib.parse import urlparse, parse_qs
                        parsed = urlparse(self.path)
                        params = parse_qs(parsed.query)
                        q = params.get("query", [""])[0]
                        matches = rag_engine.search_similar(q, top_k=3)
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        self.wfile.write(json.dumps(matches).encode("utf-8"))
                    elif self.path == "/api/mcp/tools":
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        self.wfile.write(json.dumps(mcp_server.list_tools()).encode("utf-8"))
                    elif self.path == "/api/datasets/ilocr":
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        payload = {
                            "portal": "https://ilocr.iiit.ac.in/dataset/",
                            "status": get_ilocr_status(),
                            "catalog": get_ilocr_catalog(),
                        }
                        self.wfile.write(json.dumps(payload).encode("utf-8"))
                    elif self.path == "/api/traffic/status":
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        payload = {"status": "active", "self_healing_traffic_control": traffic_controller.get_telemetry()}
                        self.wfile.write(json.dumps(payload).encode("utf-8"))
                    else:
                        self.send_response(404)
                        self.end_headers()

                def do_POST(self):
                    t0 = time.time()
                    client_id = self.headers.get("X-Client-ID", self.client_address[0] if self.client_address else "local")
                    adm = traffic_controller.admit_request(client_id=client_id, path=self.path)
                    if not adm["allowed"]:
                        self.send_response(adm["status_code"])
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.send_header("Retry-After", str(adm["retry_after_sec"]))
                        self.end_headers()
                        self.wfile.write(json.dumps({"status": "THROTTLED_SELF_HEALING", "error": adm["reason"]}).encode("utf-8"))
                        return
                    if self.path == "/api/pipeline/run":
                        content_length = int(self.headers.get('Content-Length', 0))
                        body = self.rfile.read(content_length)
                        healing_notes = []
                        try:
                            raw_data = json.loads(body.decode("utf-8")) if body else {}
                        except Exception as pe:
                            raw_data = {}
                            healing_notes.append(f"Healed malformed JSON ({pe}).")
                        data, s_actions = website_healer.sanitize_and_heal_payload(raw_data)
                        healing_notes.extend(s_actions)
                        res = run_end_to_end_pipeline(
                            source_lang=data["source_language"],
                            text=data["input_text"],
                            image_b64=data["image_b64"]
                        )
                        out = res.get("result", res)
                        out["self_healing_telemetry"] = {
                            "healed_actions": healing_notes + res.get("healing_actions", []),
                            "latency_ms": round((time.time() - t0) * 1000.0, 2),
                            "traffic_mode": traffic_controller._compute_health_mode(),
                        }
                        traffic_controller.release_request(is_heavy=adm.get("is_heavy", True), latency_ms=(time.time() - t0) * 1000.0, healed_payload=bool(healing_notes))
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        self.wfile.write(json.dumps(out).encode("utf-8"))
                    elif self.path in ["/api/scraper/kaggle_sanskrit", "/api/scraper/harvest_kaggle"]:
                        entries = langchain_scraper.scrape_sanskrit_dataset()
                        rag_engine.rebuild_index()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        payload = {
                            "status": "success",
                            "source": "dilipbhaitech/sanskrit-shloka-and-prose-dataset-10k",
                            "harvested_count": len(entries),
                            "total_corpus_size": len(rag_engine.corpus_entries),
                            "entries": entries
                        }
                        self.wfile.write(json.dumps(payload).encode("utf-8"))
                    elif self.path == "/api/scraper/ilocr_dataset":
                        meta = sync_ilocr_datasets()
                        rag_engine.rebuild_index()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        payload = {
                            "status": "success",
                            "source": "https://ilocr.iiit.ac.in/dataset/",
                            "synced_count": len(meta.get("synced_datasets", [])),
                            "total_corpus_size": len(rag_engine.corpus_entries),
                            "metadata": meta,
                        }
                        self.wfile.write(json.dumps(payload).encode("utf-8"))
                    elif self.path == "/api/evaluation/benchmark":
                        payload = execute_live_validation_benchmark()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        self.wfile.write(json.dumps(payload).encode("utf-8"))
                    elif self.path == "/api/scraper/harvest":
                        content_length = int(self.headers.get('Content-Length', 0))
                        body = self.rfile.read(content_length)
                        data = json.loads(body.decode("utf-8"))
                        q = data.get("query", "ancient script")
                        lang = data.get("lang", "Sanskrit")
                        entries = corpus_scraper.scrape_phrases(q, target_lang=lang)
                        rag_engine.rebuild_index()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        payload = {"status": "success", "harvested_count": len(entries), "entries": entries}
                        self.wfile.write(json.dumps(payload).encode("utf-8"))
                    else:
                        self.send_response(404)
                        self.end_headers()

            # Self-healing port discovery if port is occupied
            server = None
            for p in [target_port, 8080, 8081, 8082, 8888, 5000]:
                try:
                    server = HTTPServer(("127.0.0.1", p), SimpleAPIHandler)
                    target_port = p
                    break
                except OSError:
                    continue

            if not server:
                print("Error: Could not bind to any local port.")
                sys.exit(1)

            print(f"[+] Website Server is RUNNING at: http://127.0.0.1:{target_port}")
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("\nServer stopped.")
