#!/usr/bin/env python3
"""
Launcher script to run the Ancient Script Revival Website & 3-Agent Engine.
Automatically boots the server and opens the website in your browser.
"""

import sys
import os
import time
import socket
import webbrowser
import subprocess

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_SCRIPT = os.path.join(PROJECT_DIR, "backend", "app.py")

def find_available_port(preferred_port=8000):
    for port in [preferred_port, 8080, 8081, 8082, 8888, 5000]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred_port

def main():
    port = find_available_port(8000)
    url = f"http://127.0.0.1:{port}"

    print("=" * 75)
    print("   ANCIENT SCRIPT REVIVAL & SANSKRIT CONCORDANCE ENGINE - WEB PORTAL")
    print("=" * 75)
    print(f"\n[*] Initializing 3-Agent Backend on {url} ...")
    print("[*] Self-Healing Pipeline Active (Auto Dependency Resolution)")
    print("[*] Quantum NLP Optimizer Active (Ground-State Glyphs)")
    print(f"[*] Serving XML/HTML5 Web Application from: {os.path.join(PROJECT_DIR, 'web', 'index.html')}\n")

    # Start the server with the discovered free port
    cmd = [sys.executable, BACKEND_SCRIPT, "--serve", "--port", str(port)]
    server_process = subprocess.Popen(cmd)

    # Allow 1 second for socket bind
    time.sleep(1.0)

    print(f"\n[+] Website is LIVE at: \033[1;32m{url}\033[0m")
    print(f"[+] Open your browser to: {url}")
    print("[*] Press Ctrl+C in this terminal to stop the website server.\n")

    try:
        webbrowser.open(url)
    except Exception:
        pass

    try:
        server_process.wait()
    except KeyboardInterrupt:
        print("\n[*] Shutting down website server gracefully...")
        server_process.terminate()
        server_process.wait()
        print("[+] Server stopped.")

if __name__ == "__main__":
    main()
