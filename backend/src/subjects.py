import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MANIFEST_PATH = DATA_DIR / "subjects.json"
DEFAULT_SUBJECT = "general"


def normalize_subject(name: str | None) -> str:
    cleaned = (name or "").strip().lower()
    if not cleaned:
        return DEFAULT_SUBJECT
    slug = re.sub(r"[^a-z0-9]+", "-", cleaned).strip("-")
    return slug or DEFAULT_SUBJECT


def load_subject_map() -> dict[str, str]:
    if not MANIFEST_PATH.exists():
        return {}
    try:
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def save_subject_map(mapping: dict[str, str]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(mapping, indent=2), encoding="utf-8")


def get_doc_subject(modality: str, source_id: str, mapping: dict[str, str] | None = None) -> str:
    m = mapping if mapping is not None else load_subject_map()
    return m.get(f"{modality}/{source_id}", DEFAULT_SUBJECT)


def set_doc_subject(modality: str, source_id: str, subject: str) -> str:
    norm = normalize_subject(subject)
    m = load_subject_map()
    m[f"{modality}/{source_id}"] = norm
    save_subject_map(m)
    return norm


def remove_doc_subject(modality: str, source_id: str) -> None:
    m = load_subject_map()
    key = f"{modality}/{source_id}"
    if key in m:
        del m[key]
        save_subject_map(m)