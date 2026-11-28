"""
predict.py - Chay suy luan tren tap kiem thu va danh gia Accuracy / Macro-F1.
Dau vao : data/test_set.json (500 mau)
Dau ra  : predictions.json (Dinh dang: {"<PMID>": "yes" | "no" | "maybe"})
"""

import argparse
from pathlib import Path
from typing import Dict, Optional, Union

from transformers import AutoTokenizer

from src.dataset import PubMedQADataset, create_dataloader
from src.engine import predict
from src.model import BioBERTForPubMedQA, resolve_checkpoint_file
from src.utils import (
    DEFAULT_PRETRAINED_DIR,
    LABEL2ID,
    compute_metrics,
    get_amp_config,
    get_device,
    load_json,
    normalize_path,
    require_int,
    save_json,
    set_seed,
)


def _evaluate_predictions(
    predictions: Dict[str, str],
    ground_truth_path: Optional[Union[str, Path]],
) -> None:
    if not ground_truth_path or not str(ground_truth_path).strip():
        return
    gt_path = Path(ground_truth_path)
    if not gt_path.is_file():
        return

    ground_truth = load_json(gt_path)
    if not isinstance(ground_truth, dict):
        raise ValueError(f"File ground truth phai la JSON object (dict): {gt_path}")

    gt_keys = set(ground_truth.keys())
    pred_keys = set(predictions.keys())
    if gt_keys != pred_keys:
        missing = sorted(gt_keys - pred_keys)[:5]
        extra = sorted(pred_keys - gt_keys)[:5]
        raise ValueError(
            f"Tap PMID du doan khong khop ground truth "
            f"(thieu={len(gt_keys - pred_keys)} vd {missing}, "
            f"du={len(pred_keys - gt_keys)} vd {extra})."
        )

    pmids = list(ground_truth.keys())
    for pmid in pmids:
        if ground_truth[pmid] not in LABEL2ID:
            raise ValueError(
                f"Nhan ground truth khong hop le cho PMID {pmid}: {ground_truth[pmid]!r}"
            )

    metrics = compute_metrics(
        [LABEL2ID[predictions[p]] for p in pmids],
        [LABEL2ID[ground_truth[p]] for p in pmids],
    )

    print("\n" + "=" * 50)
    print("           KET QUA DANH GIA CHINH THUC")
    print("=" * 50)
    print(f" Accuracy : {metrics['accuracy'] * 100:.2f}%")
    print(f" Macro-F1 : {metrics['macro_f1'] * 100:.2f}%")
    print("-" * 50)
    print(" SO SANH VOI CAC MOC TRONG BAI BAO JIN ET AL. (2019):")
    print("  - Majority Baseline    : 55.20% Acc | 23.71% Macro-F1")
    print("  - BioBERT Multi-phase  : 68.08% Acc | 52.72% Macro-F1")
    print("  - Human Performance    : 78.00% Acc | 72.19% Macro-F1")
    print("=" * 50 + "\n")


def run_prediction(
    checkpoint_path: Union[str, Path] = "./checkpoints/final_phase/best_model.pt",
    pretrained_dir: str = DEFAULT_PRETRAINED_DIR,
    test_data_path: Union[str, Path] = "./data/test_set.json",
    ground_truth_path: Optional[Union[str, Path]] = "./data/test_ground_truth.json",
    output_predictions_path: Union[str, Path] = "./predictions.json",
    batch_size: int = 8,
    allow_untrained: bool = False,
) -> Dict[str, str]:
    require_int(batch_size, "batch_size", min_value=1)
    normalize_path(pretrained_dir, name="pretrained_dir")
    output_path = normalize_path(output_predictions_path, name="output_predictions_path")
    test_path = normalize_path(test_data_path, name="test_data_path")

    resolved_ckpt = resolve_checkpoint_file(checkpoint_path)
    if resolved_ckpt is None and not allow_untrained:
        raise FileNotFoundError(
            f"Khong tim thay checkpoint tai '{checkpoint_path}'. "
            "Hay huan luyen truoc hoac truyen --allow_untrained neu muon chay mo hinh goc."
        )
    if not test_path.is_file():
        raise FileNotFoundError(f"Khong tim thay tap kiem thu tai: {test_path}")

    print("=======================================================")
    print("   CHAY SUY LUAN VA DANH GIA TREN TAP KIEM THU TEST   ")
    print("=======================================================")
    print(f"[*] Checkpoint mo hinh   : {resolved_ckpt or checkpoint_path}")
    print(f"[*] Tap kiem thu (Test)   : {test_path}")
    print(f"[*] File ket qua du doan : {output_path}")

    device = get_device()
    set_seed(42)

    tokenizer = AutoTokenizer.from_pretrained(pretrained_dir)
    model = BioBERTForPubMedQA(pretrained_model_path=pretrained_dir, num_labels=3)

    if resolved_ckpt is not None:
        model.load_checkpoint(resolved_ckpt)
    else:
        print(
            f"[Canh bao] Khong tim thay {checkpoint_path}; "
            "tiep tuc voi trong so chua fine-tune (--allow_untrained)."
        )

    model.to(device)
    _, amp_dtype, _ = get_amp_config(device)

    test_ds = PubMedQADataset(test_path, tokenizer=tokenizer, mode="reasoning_required", padding=False)
    test_loader = create_dataloader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )

    print(f"\n[*] Dang du doan nhan cho {len(test_ds)} mau test...")
    raw_results = predict(
        model=model,
        dataloader=test_loader,
        device=device,
        amp_dtype=amp_dtype,
        desc="Predicting",
    )
    predictions = {item["pmid"]: item["pred_label"] for item in raw_results}

    saved_path = save_json(predictions, output_path, indent=4)
    print(f"\n[OK] Da luu ket qua du doan vao: {saved_path}")
    _evaluate_predictions(predictions, ground_truth_path)
    return predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chay du doan va danh gia PubMedQA")
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/final_phase/best_model.pt")
    parser.add_argument("--pretrained_dir", type=str, default=DEFAULT_PRETRAINED_DIR)
    parser.add_argument("--test_data", type=str, default="./data/test_set.json")
    parser.add_argument("--ground_truth", type=str, default="./data/test_ground_truth.json")
    parser.add_argument("--output", type=str, default="./predictions.json")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--allow_untrained", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    run_prediction(
        checkpoint_path=cli_args.checkpoint,
        pretrained_dir=cli_args.pretrained_dir,
        test_data_path=cli_args.test_data,
        ground_truth_path=cli_args.ground_truth,
        output_predictions_path=cli_args.output,
        batch_size=cli_args.batch_size,
        allow_untrained=cli_args.allow_untrained,
    )
