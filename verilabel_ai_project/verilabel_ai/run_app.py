"""
VeriLabel AI - Application Launcher
Team: Brahmastra | GITAM University
Platform: Medical Device Label Compliance Platform
Motto: "Label Smarter. Comply Better."

Run this script to launch the full VeriLabel AI platform:
    python run_app.py
"""

import sys
import os
from pathlib import Path

# Add app directory to sys.path
APP_DIR = Path(__file__).resolve().parent / "verilabel_app"
if not APP_DIR.exists():
    APP_DIR = Path(__file__).resolve().parent

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

os.chdir(str(APP_DIR))

import uvicorn

def main():
    port = int(os.environ.get("PORT", "8000"))
    is_cloud = bool(
        os.environ.get("PORT", "").strip()
        or os.environ.get("RENDER", "").strip()
        or os.environ.get("RENDER_SERVICE_ID", "").strip()
    )
    host = os.environ.get("HOST", "0.0.0.0" if is_cloud else "127.0.0.1")
    reload_enabled = not is_cloud

    print("=" * 80)
    print("   __      __        _ _           _           _        _   ")
    print("   \\ \\    / /       (_) |         | |   /\\    (_)      | |  ")
    print("    \\ \\  / /__ _ __  _| |     __ _| |  /  \\    _ ______| |  ")
    print("     \\ \\/ / _ \\ '__| | | |    / _` | | / /\\ \\  | |______| |  ")
    print("      \\  /  __/ |  | | | |___| (_| | |/ ____ \\ | |      |_|  ")
    print("       \\/ \\___|_|  |_|_|______\\__,_|_/_/    \\_\\|_|      (_)  ")
    print("=" * 80)
    print(" VERILABEL AI — AI-POWERED MEDICAL DEVICE LABEL COMPLIANCE PLATFORM")
    print(" Team: Brahmastra | GITAM (Deemed to be University), Bengaluru")
    print(" Motto: 'Label Smarter. Comply Better.'")
    print("=" * 80)
    print("\n[+] Initializing backend pipelines & database...")
    print("[+] Register an account via /register or sign in at /login.")
    print(f"[+] Starting server on http://{host}:{port} ...")
    print("=" * 80 + "\n")

    uvicorn.run(
        "server:app",
        host=host,
        port=port,
        reload=reload_enabled,
        proxy_headers=True,
        forwarded_allow_ips="*",
    )

if __name__ == "__main__":
    main()
