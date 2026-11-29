"""Download and unpack VisDrone2019-DET train and val splits into data/raw/."""

from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

SPLITS = {
    "VisDrone2019-DET-val": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip",
    "VisDrone2019-DET-train": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip",
}


def download_and_extract(name: str, url: str) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target_dir = RAW_DIR / name
    if target_dir.exists() and (target_dir / "images").exists() and (target_dir / "annotations").exists():
        n_img = len(list((target_dir / "images").glob("*.jpg")))
        n_ann = len(list((target_dir / "annotations").glob("*.txt")))
        print(f"[skip] {name} already unpacked ({n_img} images, {n_ann} annotations)")
        return

    zip_path = RAW_DIR / f"{name}.zip"
    if not zip_path.exists():
        print(f"[download] {name} <- {url}")
        urllib.request.urlretrieve(url, zip_path)
    else:
        print(f"[cached] {zip_path.name} ({zip_path.stat().st_size / 1e6:.1f} MB)")

    print(f"[extract] {zip_path.name} -> {RAW_DIR}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DIR)

    zip_path.unlink(missing_ok=True)
    n_img = len(list((target_dir / "images").glob("*.jpg")))
    n_ann = len(list((target_dir / "annotations").glob("*.txt")))
    print(f"[done] {name}: {n_img} images, {n_ann} annotations")


def main() -> None:
    for name, url in SPLITS.items():
        download_and_extract(name, url)


if __name__ == "__main__":
    main()
