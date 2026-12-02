
import sys
from pathlib import Path

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from knowledge_assistant.indexing import build_index


if __name__ == "__main__":
    result = build_index()

    print("\n========== INDEXING COMPLETE ==========")

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nRun this script again to verify idempotency.")
