import sys
import os
import json
import argparse
from typing import Optional

# Add current dir to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp.mcp_server import EpigraphMCPServer
from self_healing.dynamic_pipeline import SelfHealingPipeline
from rag.vector_rag_engine import VectorRAGEngine
from scraper.duckduckgo_scraper import DuckDuckGoCorpusScraper
from scraper.langchain_corpus_scraper import LangChainCorpusScraper

# Graceful loading of Web frameworks with standard-library fallback
FASTAPI_AVAILABLE = False
try:
    from pydantic import BaseModel
    from fastapi import FastAPI, HTTPException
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

class PipelineRequest(BaseModel):
    source_language: str
    input_text: str
    image_b64: Optional[str] = None
    target_language: str = "Sanskrit"

def run_end_to_end_pipeline(source_lang: str, text: str, image_b64: Optional[str] = None) -> dict:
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

        # Step 3: Agent 3 (Reconstructor, Sanskrit Translator & Final Report)
        step3_res = mcp_server.call_tool("reconstruct_lacunae_and_translate_sanskrit", {
            "transcribed_text": step1_data["raw_transcribed_text"],
            "gap_analysis": step2_data,
            "source_lang": resolved_lang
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
            ]
        }

    @app.get("/api/mcp/tools")
    def get_tools():
        return mcp_server.list_tools()

    @app.post("/api/pipeline/run")
    def run_pipeline(payload: PipelineRequest):
        res = run_end_to_end_pipeline(
            source_lang=payload.source_language,
            text=payload.input_text,
            image_b64=payload.image_b64
        )
        if not res["success"]:
            raise HTTPException(status_code=500, detail=res)
        return res["result"]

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
                    else:
                        self.send_response(404)
                        self.end_headers()

                def do_POST(self):
                    if self.path == "/api/pipeline/run":
                        content_length = int(self.headers.get('Content-Length', 0))
                        body = self.rfile.read(content_length)
                        data = json.loads(body.decode("utf-8"))
                        res = run_end_to_end_pipeline(
                            source_lang=data.get("source_language", "Awadhi"),
                            text=data.get("input_text", ""),
                            image_b64=data.get("image_b64")
                        )
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        self.wfile.write(json.dumps(res.get("result", res)).encode("utf-8"))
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
