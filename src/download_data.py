import shutil
from pathlib import Path

import kagglehub

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> None:
    src = Path(kagglehub.dataset_download("olistbr/brazilian-ecommerce"))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for csv in src.glob("*.csv"):
        shutil.copy2(csv, RAW_DIR / csv.name)
        print(f"copied {csv.name}")


if __name__ == "__main__":
    main()
