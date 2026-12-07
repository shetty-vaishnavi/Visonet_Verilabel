"""
VeriLabel AI - Configuration & Constants
Team: Brahmastra | GITAM University
Project: Medical Device Label Compliance Platform
"""

import importlib.util
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Set
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
VERILABEL_DIR = BASE_DIR / "verilabel"
SAMPLE_DATA_DIR = BASE_DIR / "sample_data"
SYMBOLS_DIR = VERILABEL_DIR / "modules" / "vision" / "templates"
RULES_FILE = VERILABEL_DIR / "modules" / "compliance" / "rules.json"
DATABASE_PATH = BASE_DIR / "verilabel_audit.db"


def is_render_environment() -> bool:
    """Returns True when running inside a Render deployment environment."""
    return bool(os.environ.get("RENDER", "").strip() or os.environ.get("RENDER_SERVICE_ID", "").strip())


def normalize_database_url(raw_url: str) -> str:
    """Normalizes DATABASE_URL for SQLAlchemy 2.0 + installed Postgres driver and Render SSL."""
    url = (raw_url or "").strip()
    if not url:
        return ""
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]

    if url.startswith("postgresql://"):
        if importlib.util.find_spec("psycopg2") is not None:
            url = "postgresql+psycopg2://" + url[len("postgresql://"):]
        elif importlib.util.find_spec("psycopg") is not None:
            url = "postgresql+psycopg://" + url[len("postgresql://"):]

    if url.startswith("postgresql"):
        parsed = urlparse(url)
        hostname = (parsed.hostname or "").lower()
        query_items = dict(parse_qsl(parsed.query, keep_blank_values=True))
        if hostname.endswith(".render.com") and "sslmode" not in query_items:
            query_items["sslmode"] = "require"
            parsed = parsed._replace(query=urlencode(query_items))
            url = urlunparse(parsed)
    return url


def get_database_url() -> str:
    """Reads and normalizes DATABASE_URL from environment variables."""
    return normalize_database_url(os.environ.get("DATABASE_URL", ""))


def redact_database_url(url: str) -> str:
    """Redacts password before logging a database URL."""
    if not url or url.startswith("sqlite"):
        return url
    parsed = urlparse(url)
    if parsed.password is None:
        return url
    host = parsed.hostname or ""
    port_part = f":{parsed.port}" if parsed.port else ""
    user_part = f"{parsed.username}:***" if parsed.username else "***"
    netloc = f"{user_part}@{host}{port_part}"
    return urlunparse(parsed._replace(netloc=netloc))

# Supported File Types
ALLOWED_IMAGE_EXTENSIONS: Set[str] = {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}
ALLOWED_DOCUMENT_EXTENSIONS: Set[str] = {".pdf"}
ALL_ALLOWED_EXTENSIONS: Set[str] = ALLOWED_IMAGE_EXTENSIONS.union(ALLOWED_DOCUMENT_EXTENSIONS)

# Max file size: 25 MB
MAX_FILE_SIZE_BYTES: int = 25 * 1024 * 1024

# Compliance Scoring & Thresholds
COMPLIANCE_SCORE_PASS: float = 95.0
COMPLIANCE_SCORE_CONDITIONAL: float = 80.0

# Computer Vision & Template Matching Thresholds
DEFAULT_SYMBOL_MATCH_THRESHOLD: float = 0.52
MULTI_SCALE_LEVELS: List[float] = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0, 1.15, 1.25]

# OCR Settings
OCR_CONFIDENCE_THRESHOLD: float = 0.50

# Regulatory Standards References
STANDARDS = {
    "FDA": "FDA 21 CFR Part 801 (Medical Device Labeling) & Part 830 (Unique Device Identification)",
    "EU_MDR": "EU MDR 2017/745 Annex I, Chapter III (Requirements regarding device information)",
    "ISO": "ISO 15223-1:2021 (Symbols to be used with information to be supplied by the manufacturer)",
    "GS1": "GS1 General Specifications - Healthcare UDI Barcode Standards"
}

@dataclass
class AppConfig:
    """Runtime configuration container with sensible defaults."""
    base_dir: Path = BASE_DIR
    db_path: Path = DATABASE_PATH
    database_url: str = field(default_factory=get_database_url)
    symbols_dir: Path = SYMBOLS_DIR
    rules_file: Path = RULES_FILE
    ocr_confidence_min: float = OCR_CONFIDENCE_THRESHOLD
    symbol_match_min: float = DEFAULT_SYMBOL_MATCH_THRESHOLD
    debug_mode: bool = False
    enable_gpu: bool = False

# Global Default Config
config = AppConfig()
