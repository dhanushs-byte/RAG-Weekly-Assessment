
from pathlib import Path
from typing import Dict, List


def load_documents(folder: Path) -> List[Dict]:
    docs = []

    for path in sorted(folder.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()

        if not text:
            continue

        name = path.stem

        # Assign year metadata
        year = 2022 if "archived" in name.lower() else 2026

        # Assign department metadata
        department = (
            "HR"
            if any(term in name.lower() for term in [
                "leave",
                "attendance",
                "benefit",
                "performance"
            ])
            else "Operations"
        )

        docs.append({
            "doc_id": name,
            "source": path.name,
            "text": text,
            "department": department,
            "year": year,
        })

    return docs
