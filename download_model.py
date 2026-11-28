"""
download_model.py - Download pretrained BioBERT weights and tokenizer from Hugging Face Hub.
"""

import argparse
from pathlib import Path
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL_ID = "dmis-lab/biobert-v1.1"
DEFAULT_SAVE_DIR = "./pretrained_models/biobert-v1.1"


def _report_saved_files(save_path: Path) -> None:
    print("\n[OK] Hoan tat! Danh sach file da luu:")
    total_size_mb = 0.0
    for filepath in sorted(save_path.iterdir()):
        if filepath.is_file():
            size_mb = filepath.stat().st_size / (1024 * 1024)
            total_size_mb += size_mb
            print(f" - {filepath.name:<30} ({size_mb:.2f} MB)")
    print(f"Tong dung luong: {total_size_mb:.2f} MB\n")


def _has_existing_model_artifacts(save_path: Path) -> bool:
    if not save_path.is_dir():
        return False
    has_config = (save_path / "config.json").is_file()
    has_weights = any(
        (save_path / name).is_file()
        for name in (
            "model.safetensors",
            "pytorch_model.bin",
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
        )
    )
    has_tokenizer = any(
        (save_path / name).is_file()
        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.txt")
    )
    return has_config and has_weights and has_tokenizer


def download_and_save_model(
    model_id: str = DEFAULT_MODEL_ID,
    save_dir: str = DEFAULT_SAVE_DIR,
    skip_existing: bool = False,
) -> Path:
    """
    Tai mo hinh goc va tokenizer tu Hugging Face Hub ve thu muc cuc bo.
    """
    if not model_id or not model_id.strip():
        raise ValueError("model_id khong duoc de trong.")
    if save_dir is None or not str(save_dir).strip():
        raise ValueError("save_dir khong duoc de trong.")

    save_path = Path(save_dir)
    print(f"[*] Bat dau tai mo hinh: {model_id}")
    print(f"[*] Thu muc luu tru: {save_path.resolve()}")

    if skip_existing and _has_existing_model_artifacts(save_path):
        print("[*] Mo hinh da ton tai cuc bo, bo qua buoc tai lai (--skip_existing).")
        _report_saved_files(save_path)
        return save_path

    save_path.mkdir(parents=True, exist_ok=True)

    print("[1/2] Dang tai Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.save_pretrained(save_path)
    print("      -> Tokenizer da duoc luu thanh cong.")

    print("[2/2] Dang tai Model Weights...")
    model = AutoModel.from_pretrained(model_id)
    model.save_pretrained(save_path)
    print("      -> Model weights da duoc luu thanh cong.")

    _report_saved_files(save_path)
    return save_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tai mo hinh goc BioBERT ve may cuc bo")
    parser.add_argument(
        "--model_id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help="Ten model tren Hugging Face Hub",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=DEFAULT_SAVE_DIR,
        help="Thu muc luu tru cuc bo",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Bo qua tai neu thu muc da co config va weights",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_and_save_model(
        model_id=args.model_id,
        save_dir=args.save_dir,
        skip_existing=args.skip_existing,
    )
