"""Download the IBM Telco Customer Churn dataset into data/raw/."""
from pathlib import Path
import urllib.request

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
DEST = Path(__file__).resolve().parents[1] / "data" / "raw" / "Telco-Customer-Churn.csv"


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"Already present: {DEST}")
        return
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, DEST)
    n = sum(1 for _ in DEST.open(encoding="utf-8")) - 1
    print(f"Saved {n} rows to {DEST}")


if __name__ == "__main__":
    main()
