"""
src/bootstrap.py - Sinh nhan gia cho PQA-U theo Bootstrapping 3 buoc (Jin et al., Muc 4.3):
  1. Huan luyen BioBERT tren PQA-A o che do reasoning-free (Question, Long Answer) -> theta_B1 (Eq. 2)
  2. Fine-tune tiep tren PQA-L o che do reasoning-free -> theta_B2 (Eq. 3)
  3. Suy luan tren PQA-U bang theta_B2 va chon tap con co do tu tin cao nhat
     giu nguyen ty le nhan PQA-L (55.2% yes, 33.8% no, 11.0% maybe) (Eq. 4).
"""

import argparse
from itertools import islice
import logging
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoTokenizer

from src.dataset import (
    PubMedQADataset,
    build_train_val_dataloaders,
    create_dataloader,
    load_pubmedqa_raw_data,
)
from src.engine import TrainConfig, fit_stage, predict
from src.model import BioBERTForPubMedQA
from src.utils import (
    DEFAULT_PRETRAINED_DIR,
    PQAL_LABEL_RATIOS,
    get_amp_config,
    get_device,
    normalize_path,
    release_cuda_memory,
    require_float,
    require_int,
    save_json,
    set_seed,
    setup_logger,
)


def default_bootstrapped_path(
    data_dir: Union[str, Path] = "./data",
    fold: int = 0,
    dry_run: bool = False,
) -> Path:
    """Tra ve duong dan pseudo-label mac dinh theo fold (tranh ro ri giua cac fold)."""
    require_int(fold, "fold", min_value=0)
    filename = "bootstrapped_pqau.json" if fold == 0 else f"bootstrapped_pqau_fold{fold}.json"
    base_dir = Path("./trash/dry_run") if dry_run else normalize_path(data_dir, name="data_dir")
    return base_dir / filename


def _run_reasoning_free_stage(
    model: BioBERTForPubMedQA,
    train_path: Path,
    tokenizer: Any,
    epochs: int,
    train_cfg: TrainConfig,
    device: torch.device,
    logger: logging.Logger,
    stage_name: str,
    val_path: Optional[Path] = None,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    num_workers: int = 0,
) -> None:
    """Chay 1 buoc huan luyen reasoning-free (beta=0) bang vong lap fit_stage dung chung."""
    train_loader, val_loader = build_train_val_dataloaders(
        train_data=train_path,
        tokenizer=tokenizer,
        batch_size=train_cfg.batch_size,
        mode="reasoning_free",
        val_data=val_path,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
        pin_memory=(device.type == "cuda"),
        num_workers=num_workers,
    )
    logger.info(f"[{stage_name}] Huan luyen tren {len(train_loader.dataset)} mau ({epochs} epoch)...")
    fit_stage(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        train_cfg=train_cfg,
        device=device,
        stage_name=stage_name,
        logger=logger,
        restore_best_in_memory=(val_loader is not None),
    )


def select_balanced_pseudo_labels(
    scored_predictions: List[Dict[str, Any]],
    raw_data: Dict[str, Dict[str, Any]],
    target_ratios: Dict[str, float] = PQAL_LABEL_RATIOS,
    min_confidence: float = 0.0,
    max_samples: Optional[int] = None,
    logger: Optional[logging.Logger] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int]]:
    """
    Chon loc cac mau pseudo-label co do tu tin softmax cao nhat cho tung lop
    theo ty le chuan cua PQA-L (Eq. 4, Jin et al. 2019).
    """
    if not isinstance(raw_data, dict):
        raise ValueError("raw_data phai la dict.")
    for label, ratio in target_ratios.items():
        require_float(ratio, f"target_ratios[{label!r}]", min_value=0.0)
    ratio_sum = sum(target_ratios.values())
    if ratio_sum <= 0:
        raise ValueError("Tong target_ratios phai > 0.")
    min_confidence = require_float(min_confidence, "min_confidence", min_value=0.0, max_value=1.0)
    if max_samples is not None:
        require_int(max_samples, "max_samples", min_value=1)

    norm_ratios = {k: v / ratio_sum for k, v in target_ratios.items() if v > 0}

    # Khu trung lap PMID: giu du doan co do tu tin cao nhat cho moi PMID
    dedup_by_pmid: Dict[str, Dict[str, Any]] = {}
    for item in scored_predictions:
        pmid = str(item["pmid"])
        if pmid not in raw_data:
            raise KeyError(f"PMID {pmid!r} trong scored_predictions khong ton tai trong raw_data.")
        if not isinstance(raw_data[pmid], dict):
            raise ValueError(f"Du lieu cua PMID {pmid!r} trong raw_data phai la dict.")

        conf = float(item["confidence"])
        if not math.isfinite(conf):
            raise FloatingPointError(f"Do tu tin khong huu han cho PMID {pmid}: {conf!r}")

        label = item["pred_label"]
        if label in norm_ratios and conf >= min_confidence:
            prev = dedup_by_pmid.get(pmid)
            if prev is None or conf > float(prev["confidence"]):
                dedup_by_pmid[pmid] = {**item, "pmid": pmid, "confidence": conf}

    by_label: Dict[str, List[Dict[str, Any]]] = {label: [] for label in norm_ratios}
    for item in dedup_by_pmid.values():
        by_label[item["pred_label"]].append(item)
    for items in by_label.values():
        items.sort(key=lambda x: x["confidence"], reverse=True)

    max_balanced = min(
        int((len(by_label[label]) / ratio) + 1e-9) for label, ratio in norm_ratios.items()
    )

    selected_items: List[Dict[str, Any]] = []
    if max_balanced > 0:
        target_total = min(max_balanced, max_samples) if max_samples is not None else max_balanced
        quotas = {
            label: min(len(by_label[label]), int((target_total * ratio) + 1e-9))
            for label, ratio in norm_ratios.items()
        }
        if all(q >= 1 for q in quotas.values()):
            for label, quota in quotas.items():
                selected_items.extend(by_label[label][:quota])

    if not selected_items:
        if logger is not None:
            logger.warning(
                "Khong du mau o mot hoac nhieu lop de chia dung ty le PQA-L; "
                "fallback lay cac mau hop le theo do tu tin giam dan."
            )
        all_filtered = sorted(
            (item for items in by_label.values() for item in items),
            key=lambda x: x["confidence"],
            reverse=True,
        )
        selected_items = all_filtered[:max_samples] if max_samples is not None else all_filtered

    bootstrapped_data: Dict[str, Dict[str, Any]] = {}
    counts: Dict[str, int] = {label: 0 for label in norm_ratios}
    for item in selected_items:
        pmid = item["pmid"]
        bootstrapped_data[pmid] = {**raw_data[pmid], "final_decision": item["pred_label"]}
        counts[item["pred_label"]] += 1

    return bootstrapped_data, counts


def run_bootstrapping(
    pretrained_path: str = DEFAULT_PRETRAINED_DIR,
    data_dir: Union[str, Path] = "./data",
    fold: int = 0,
    output_pseudo_path: Optional[Union[str, Path]] = None,
    train_cfg: Optional[TrainConfig] = None,
    batch_size: int = 4,
    grad_accum_steps: int = 4,
    lr: float = 2e-5,
    warmup_ratio: float = 0.1,
    epochs_pqaa: int = 1,
    epochs_pqal: int = 10,
    min_confidence: float = 0.0,
    max_pseudo_samples: Optional[int] = None,
    num_workers: int = 0,
    dry_run: bool = False,
    seed: int = 42,
    tokenizer: Optional[Any] = None,
    device: Optional[torch.device] = None,
    logger: Optional[logging.Logger] = None,
) -> Path:
    """Thuc thi pipeline Bootstrapping 3 buoc (beta=0) va luu tap PQA-U da gan nhan gia."""
    normalize_path(pretrained_path, name="pretrained_path")
    require_int(fold, "fold", min_value=0)
    require_int(epochs_pqaa, "epochs_pqaa", min_value=1)
    require_int(epochs_pqal, "epochs_pqal", min_value=1)
    require_int(num_workers, "num_workers", min_value=0)
    min_confidence = require_float(min_confidence, "min_confidence", min_value=0.0, max_value=1.0)
    if max_pseudo_samples is not None:
        require_int(max_pseudo_samples, "max_pseudo_samples", min_value=1)

    cfg = train_cfg or TrainConfig(
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        lr=lr,
        warmup_ratio=warmup_ratio,
    )
    data_root = normalize_path(data_dir, name="data_dir")
    resolved_output = (
        normalize_path(output_pseudo_path, name="output_pseudo_path")
        if output_pseudo_path is not None
        else default_bootstrapped_path(data_root, fold=fold, dry_run=dry_run)
    )

    log = logger or setup_logger("Bootstrapping")
    resolved_device = device or get_device(log)
    set_seed(seed)
    tok = tokenizer or AutoTokenizer.from_pretrained(pretrained_path)

    log.info("=== BAT DAU QUY TRINH BOOTSTRAPPING (REASONING-FREE, beta=0) ===")
    model: Optional[BioBERTForPubMedQA] = None
    try:
        model = BioBERTForPubMedQA(pretrained_model_path=pretrained_path, num_labels=3).to(
            resolved_device
        )

        # Buoc 1: Train theta_B1 tren PQA-A (Eq. 2, danh gia tren pqaa_dev_set theo Bang 7)
        _run_reasoning_free_stage(
            model=model,
            train_path=data_root / "pqaa_train_set.json",
            val_path=data_root / "pqaa_dev_set.json",
            tokenizer=tok,
            epochs=1 if dry_run else epochs_pqaa,
            train_cfg=cfg,
            device=resolved_device,
            logger=log,
            stage_name="Buoc 1/3 (theta_B1 PQA-A)",
            max_train_samples=500 if dry_run else None,
            max_val_samples=50 if dry_run else None,
            num_workers=num_workers,
        )

        # Buoc 2: Fine-tune theta_B2 tren PQA-L (Eq. 3, khoi phuc epoch val tot nhat theo Bang 7)
        _run_reasoning_free_stage(
            model=model,
            train_path=data_root / f"pqal_fold{fold}" / "train_set.json",
            val_path=data_root / f"pqal_fold{fold}" / "dev_set.json",
            tokenizer=tok,
            epochs=1 if dry_run else epochs_pqal,
            train_cfg=cfg,
            device=resolved_device,
            logger=log,
            stage_name="Buoc 2/3 (theta_B2 PQA-L)",
            max_train_samples=100 if dry_run else None,
            max_val_samples=20 if dry_run else None,
            num_workers=num_workers,
        )

        # Buoc 3: Suy luan tren PQA-U va chon loc nhan gia can bang theo ty le PQA-L (Eq. 4)
        log.info("[Buoc 3/3] Dang doc du lieu PQA-U va suy luan theo batch...")
        ori_pqau = load_pubmedqa_raw_data(data_root / "ori_pqau.json")
        u_subset = dict(islice(ori_pqau.items(), 500)) if dry_run else ori_pqau

        u_dataset = PubMedQADataset(u_subset, tokenizer=tok, mode="reasoning_free", padding=False)
        if len(u_dataset) == 0:
            raise ValueError("Tap du lieu PQA-U rong (0 mau), khong the bootstrap.")

        u_loader = create_dataloader(
            u_dataset,
            batch_size=max(cfg.batch_size * 2, 8),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(resolved_device.type == "cuda"),
        )
        _, amp_dtype, _ = get_amp_config(resolved_device)
        scored_predictions = predict(
            model=model,
            dataloader=u_loader,
            device=resolved_device,
            amp_dtype=amp_dtype,
            desc="Pseudo-Labeling PQA-U",
        )

        bootstrapped_data, counts = select_balanced_pseudo_labels(
            scored_predictions=scored_predictions,
            raw_data=u_subset,
            target_ratios=PQAL_LABEL_RATIOS,
            min_confidence=min_confidence,
            max_samples=max_pseudo_samples,
            logger=log,
        )
        if not bootstrapped_data:
            raise ValueError("Bootstrapping khong chon duoc mau pseudo-label nao.")

        saved_path = save_json(bootstrapped_data, resolved_output, indent=2)
        log.info(
            f"[OK] Da luu {len(bootstrapped_data)} mau pseudo-label tai {saved_path} "
            f"(yes: {counts.get('yes', 0)}, no: {counts.get('no', 0)}, maybe: {counts.get('maybe', 0)})"
        )
        return saved_path
    finally:
        del model
        release_cuda_memory(resolved_device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chay quy trinh Bootstrapping tren PQA-U")
    parser.add_argument("--pretrained_dir", type=str, default=DEFAULT_PRETRAINED_DIR)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--epochs_pqaa", type=int, default=1)
    parser.add_argument("--epochs_pqal", type=int, default=10)
    parser.add_argument("--min_confidence", type=float, default=0.0)
    parser.add_argument("--max_pseudo_samples", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true", help="Chay thu nhanh voi tap mau nho")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    run_bootstrapping(
        pretrained_path=cli_args.pretrained_dir,
        data_dir=cli_args.data_dir,
        fold=cli_args.fold,
        output_pseudo_path=cli_args.output,
        train_cfg=TrainConfig(
            batch_size=cli_args.batch_size,
            grad_accum_steps=cli_args.grad_accum_steps,
            lr=cli_args.lr,
            warmup_ratio=cli_args.warmup_ratio,
        ),
        epochs_pqaa=cli_args.epochs_pqaa,
        epochs_pqal=cli_args.epochs_pqal,
        min_confidence=cli_args.min_confidence,
        max_pseudo_samples=cli_args.max_pseudo_samples,
        num_workers=cli_args.num_workers,
        dry_run=cli_args.dry_run,
        seed=cli_args.seed,
    )
