"""
predict.py - Chay suy luan tren tap kiem thu va danh gia Accuracy / Macro-F1.
Ho tro ca 1 checkpoint (1 fold) va nhieu checkpoint (10-fold CV theo Bang 5 + Soft-Voting Ensemble).
Dau vao : data/test_set.json (500 mau)
Dau ra  : predictions.json (Dinh dang: {"<PMID>": "yes" | "no" | "maybe"})
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
from transformers import AutoTokenizer

from src.dataset import PubMedQADataset, create_dataloader
from src.engine import predict
from src.model import BioBERTForPubMedQA, resolve_checkpoint_file
from src.utils import (
    DEFAULT_PRETRAINED_DIR,
    ID2LABEL,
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


def _load_ground_truth(
    ground_truth_path: Optional[Union[str, Path]],
    pred_keys: set,
) -> Optional[Dict[str, str]]:
    if not ground_truth_path or not str(ground_truth_path).strip():
        return None
    gt_path = Path(ground_truth_path)
    if not gt_path.is_file():
        return None

    ground_truth = load_json(gt_path)
    if not isinstance(ground_truth, dict):
        raise ValueError(f"File ground truth phai la JSON object (dict): {gt_path}")

    gt_keys = set(ground_truth.keys())
    if gt_keys != pred_keys:
        missing = sorted(gt_keys - pred_keys)[:5]
        extra = sorted(pred_keys - gt_keys)[:5]
        raise ValueError(
            f"Tap PMID du doan khong khop ground truth "
            f"(thieu={len(gt_keys - pred_keys)} vd {missing}, "
            f"du={len(pred_keys - gt_keys)} vd {extra})."
        )
    for pmid, label in ground_truth.items():
        if label not in LABEL2ID:
            raise ValueError(f"Nhan ground truth khong hop le cho PMID {pmid}: {label!r}")
    return ground_truth


def _score_predictions(
    predictions: Dict[str, str],
    ground_truth: Dict[str, str],
) -> Dict[str, float]:
    pmids = list(ground_truth.keys())
    return compute_metrics(
        [LABEL2ID[predictions[p]] for p in pmids],
        [LABEL2ID[ground_truth[p]] for p in pmids],
    )


def _print_report(
    final_metrics: Dict[str, float],
    fold_metrics: Optional[List[Dict[str, float]]] = None,
) -> None:
    print("\n" + "=" * 54)
    print("             KET QUA DANH GIA CHINH THUC")
    print("=" * 54)
    if fold_metrics and len(fold_metrics) > 1:
        accs = [m["accuracy"] * 100 for m in fold_metrics]
        f1s = [m["macro_f1"] * 100 for m in fold_metrics]
        print(f" Trung binh {len(fold_metrics)} folds (chuan Bang 5 Jin et al.):")
        print(f"   Accuracy : {np.mean(accs):.2f}% +/- {np.std(accs):.2f}%")
        print(f"   Macro-F1 : {np.mean(f1s):.2f}% +/- {np.std(f1s):.2f}%")
        print("-" * 54)
        print(" Soft-Voting Ensemble (trung binh xac suat softmax):")
    print(f"   Accuracy : {final_metrics['accuracy'] * 100:.2f}%")
    print(f"   Macro-F1 : {final_metrics['macro_f1'] * 100:.2f}%")
    print("-" * 54)
    print(" SO SANH VOI CAC MOC TRONG BAI BAO JIN ET AL. (2019):")
    print("  - Majority Baseline    : 55.20% Acc | 23.71% Macro-F1")
    print("  - BioBERT Multi-phase  : 68.08% Acc | 52.72% Macro-F1")
    print("  - Human Performance    : 78.00% Acc | 72.19% Macro-F1")
    print("=" * 54 + "\n")


def run_prediction(
    checkpoint_path: Union[str, Path, Sequence[Union[str, Path]]] = "./checkpoints/final_phase/best_model.pt",
    pretrained_dir: str = DEFAULT_PRETRAINED_DIR,
    test_data_path: Union[str, Path] = "./data/test_set.json",
    ground_truth_path: Optional[Union[str, Path]] = "./data/test_ground_truth.json",
    output_predictions_path: Union[str, Path] = "./predictions.json",
    batch_size: int = 8,
    num_workers: int = 0,
    allow_untrained: bool = False,
) -> Dict[str, str]:
    require_int(batch_size, "batch_size", min_value=1)
    require_int(num_workers, "num_workers", min_value=0)
    normalize_path(pretrained_dir, name="pretrained_dir")
    output_path = normalize_path(output_predictions_path, name="output_predictions_path")
    test_path = normalize_path(test_data_path, name="test_data_path")

    ckpt_inputs: List[Union[str, Path]] = (
        [checkpoint_path] if isinstance(checkpoint_path, (str, Path)) else list(checkpoint_path)
    )
    if not ckpt_inputs:
        raise ValueError("checkpoint_path khong duoc rong.")

    resolved_ckpts: List[Optional[Path]] = []
    for ckpt in ckpt_inputs:
        resolved = resolve_checkpoint_file(ckpt)
        if resolved is None and not allow_untrained:
            raise FileNotFoundError(
                f"Khong tim thay checkpoint tai '{ckpt}'. "
                "Hay huan luyen truoc hoac truyen --allow_untrained neu muon chay mo hinh goc."
            )
        resolved_ckpts.append(resolved)

    if not test_path.is_file():
        raise FileNotFoundError(f"Khong tim thay tap kiem thu tai: {test_path}")

    print("=======================================================")
    print("   CHAY SUY LUAN VA DANH GIA TREN TAP KIEM THU TEST   ")
    print("=======================================================")
    print(f"[*] So checkpoint        : {len(resolved_ckpts)}")
    print(f"[*] Tap kiem thu (Test)  : {test_path}")
    print(f"[*] File ket qua du doan : {output_path}")

    device = get_device()
    set_seed(42)

    tokenizer = AutoTokenizer.from_pretrained(pretrained_dir)
    test_ds = PubMedQADataset(test_path, tokenizer=tokenizer, mode="reasoning_required", padding=False)
    test_loader = create_dataloader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    _, amp_dtype, _ = get_amp_config(device)

    model = BioBERTForPubMedQA(pretrained_model_path=pretrained_dir, num_labels=3).to(device)

    per_ckpt_preds: List[Dict[str, str]] = []
    prob_sum: Dict[str, np.ndarray] = {}

    for idx, (orig_ckpt, resolved_ckpt) in enumerate(zip(ckpt_inputs, resolved_ckpts), 1):
        if resolved_ckpt is not None:
            model.load_checkpoint(resolved_ckpt)
            model.to(device)
        else:
            print(
                f"[Canh bao] Khong tim thay {orig_ckpt}; "
                "tiep tuc voi trong so chua fine-tune (--allow_untrained)."
            )

        desc = f"Predicting ({idx}/{len(resolved_ckpts)})" if len(resolved_ckpts) > 1 else "Predicting"
        raw_results = predict(
            model=model,
            dataloader=test_loader,
            device=device,
            amp_dtype=amp_dtype,
            desc=desc,
        )
        per_ckpt_preds.append({item["pmid"]: item["pred_label"] for item in raw_results})
        for item in raw_results:
            pmid = item["pmid"]
            probs = np.asarray(item["probs"], dtype=np.float64)
            prob_sum[pmid] = probs if pmid not in prob_sum else (prob_sum[pmid] + probs)

    if len(per_ckpt_preds) == 1:
        predictions = per_ckpt_preds[0]
    else:
        predictions = {
            pmid: ID2LABEL[int(np.argmax(avg_probs))] for pmid, avg_probs in prob_sum.items()
        }

    saved_path = save_json(predictions, output_path, indent=4)
    print(f"\n[OK] Da luu ket qua du doan vao: {saved_path}")

    ground_truth = _load_ground_truth(ground_truth_path, set(predictions.keys()))
    if ground_truth is not None:
        fold_metrics = [_score_predictions(preds, ground_truth) for preds in per_ckpt_preds]
        final_metrics = (
            fold_metrics[0]
            if len(fold_metrics) == 1
            else _score_predictions(predictions, ground_truth)
        )
        _print_report(final_metrics, fold_metrics=fold_metrics if len(fold_metrics) > 1 else None)

    return predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chay du doan va danh gia PubMedQA")
    parser.add_argument(
        "--checkpoint",
        type=str,
        nargs="+",
        default=["./checkpoints/final_phase/best_model.pt"],
        help="Mot hoac nhieu duong dan checkpoint (vd 10 fold de tinh trung binh Bang 5 + ensemble)",
    )
    parser.add_argument("--pretrained_dir", type=str, default=DEFAULT_PRETRAINED_DIR)
    parser.add_argument("--test_data", type=str, default="./data/test_set.json")
    parser.add_argument("--ground_truth", type=str, default="./data/test_ground_truth.json")
    parser.add_argument("--output", type=str, default="./predictions.json")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--allow_untrained", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    ckpt_arg: Union[str, List[str]] = (
        cli_args.checkpoint[0] if len(cli_args.checkpoint) == 1 else cli_args.checkpoint
    )
    run_prediction(
        checkpoint_path=ckpt_arg,
        pretrained_dir=cli_args.pretrained_dir,
        test_data_path=cli_args.test_data,
        ground_truth_path=cli_args.ground_truth,
        output_predictions_path=cli_args.output,
        batch_size=cli_args.batch_size,
        num_workers=cli_args.num_workers,
        allow_untrained=cli_args.allow_untrained,
    )
