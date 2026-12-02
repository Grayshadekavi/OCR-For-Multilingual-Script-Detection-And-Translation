#!/usr/bin/env python3
"""
1-Click Launcher for the LangChain Multilingual Web Corpus Scraper.
Scrapes the web, builds persistent corpora, and updates FAISS vector indexing.
"""

import sys
import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRAPER_SCRIPT = os.path.join(PROJECT_DIR, "backend", "scraper", "langchain_corpus_scraper.py")

if __name__ == "__main__":
    import subprocess
    cmd = [sys.executable, SCRAPER_SCRIPT] + sys.argv[1:]
    subprocess.run(cmd)
