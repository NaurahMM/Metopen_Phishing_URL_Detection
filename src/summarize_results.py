import json
from pathlib import Path
import pandas as pd

ARTIFACT_DIR = Path("artifacts")


def main() -> None:
    files = sorted(ARTIFACT_DIR.glob("*.json"))
    if not files:
        print("Belum ada artefak hasil evaluasi di folder artifacts/.")
        return

    records = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    main()