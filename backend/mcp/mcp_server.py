import json
from typing import Dict, Any, List
from agents.agent1_vision_ocr import VisionOCRAgent
from agents.agent2_gap_analyzer import GapAnalyzerAgent
from agents.agent3_reconstructor import ReconstructorAgent
from self_healing.dynamic_pipeline import SelfHealingPipeline

class EpigraphMCPServer:
    """
    Model Context Protocol (MCP) Server for Ancient Script & Sanskrit Revival.
    Exposes structured tools conforming to the MCP specification for agent orchestration.
    """

    def __init__(self):
        self.agent1 = VisionOCRAgent()
        self.agent2 = GapAnalyzerAgent()
        self.agent3 = ReconstructorAgent()

    def list_tools(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "transcribe_epigraph_blip2_ocr",
                "description": "Agent 1 tool: Performs OCR, handwriting recognition, and BLIP-2 visual inspection on ancient manuscripts.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Raw transcription or fragment"},
                        "image_b64": {"type": "string", "description": "Base64 encoded manuscript image"},
                        "source_lang": {"type": "string", "description": "Ancient or regional language"}
                    },
                    "required": ["source_lang"]
                }
            },
            {
                "name": "validate_philological_gaps",
                "description": "Agent 2 tool: Scans manuscript transcription for broken glyphs, missing odds, and phonotactic lacunae.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "transcription": {"type": "string", "description": "Transcribed manuscript text"},
                        "source_lang": {"type": "string", "description": "Source language code"}
                    },
                    "required": ["transcription", "source_lang"]
                }
            },
            {
                "name": "reconstruct_lacunae_and_translate_sanskrit",
                "description": "Agent 3 tool: Restores missing characters via Quantum NLP, translates to/from Sanskrit, and outputs the forensic report.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "transcribed_text": {"type": "string", "description": "Source text with gaps"},
                        "gap_analysis": {"type": "object", "description": "Output from Agent 2"},
                        "source_lang": {"type": "string", "description": "Source language"}
                    },
                    "required": ["transcribed_text", "gap_analysis", "source_lang"]
                }
            }
        ]

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes the tool wrapped within the Self-Healing execution pipeline.
        """
        def _exec():
            if tool_name == "transcribe_epigraph_blip2_ocr":
                return self.agent1.process_manuscript(
                    input_text=arguments.get("text"),
                    image_b64=arguments.get("image_b64"),
                    source_lang=arguments.get("source_lang", "Awadhi")
                )
            elif tool_name == "validate_philological_gaps":
                return self.agent2.analyze_gaps(
                    text=arguments.get("transcription", ""),
                    source_lang=arguments.get("source_lang", "Awadhi")
                )
            elif tool_name == "reconstruct_lacunae_and_translate_sanskrit":
                return self.agent3.reconstruct_and_translate(
                    transcribed_text=arguments.get("transcribed_text", ""),
                    gap_analysis=arguments.get("gap_analysis", {}),
                    source_lang=arguments.get("source_lang", "Awadhi"),
                    style_profile=arguments.get("style_profile"),
                    reference_text=arguments.get("reference_text")
                )
            else:
                raise ValueError(f"Unknown MCP tool: {tool_name}")

        return SelfHealingPipeline.execute_with_healing(_exec)
