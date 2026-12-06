"""Download and extract the official Mall crowd dataset from CUHK."""
import hashlib
from pathlib import Path
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = ROOT / "data" / "raw" / "mall"
ZIP_PATH = TARGET_DIR / "mall_dataset.zip"
URL = "http://personal.ie.cuhk.edu.hk/~ccloy/files/datasets/mall_dataset.zip"


def download_with_progress(url: str, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Connecting to {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as response:
        total_size = int(response.headers.get("content-length", 0))
        downloaded = 0
        chunk_size = 1024 * 1024  # 1MB
        print(f"Downloading {total_size / (1024 * 1024):.2f} MB to {output_path}...")
        with open(output_path, "wb") as f:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    pct = (downloaded / total_size) * 100
                    sys.stdout.write(f"\rProgress: {downloaded / (1024 * 1024):.2f}/{total_size / (1024 * 1024):.2f} MB ({pct:.1f}%)")
                    sys.stdout.flush()
    print("\nDownload complete.")


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main():
    if not ZIP_PATH.exists() or ZIP_PATH.stat().st_size != 91833998:
        download_with_progress(URL, ZIP_PATH)
    else:
        print(f"Zip archive already present: {ZIP_PATH} ({ZIP_PATH.stat().st_size} bytes)")

    sha256 = compute_sha256(ZIP_PATH)
    print(f"SHA-256 Digest: {sha256}")

    print("Extracting archive...")
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(TARGET_DIR)
    print(f"Extracted to {TARGET_DIR}")

    # Inspect contents
    extracted_items = list(TARGET_DIR.iterdir())
    print("Top-level directory contents:")
    for item in extracted_items:
        print(f"  {item.name} ({'dir' if item.is_dir() else f'{item.stat().st_size} bytes'})")


if __name__ == "__main__":
    main()
