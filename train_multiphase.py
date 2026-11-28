"""
train_multiphase.py - Dieu phoi huan luyen BioBERT theo 3 phase cua Jin et al. (2019).

Cac phase:
  --phase 1     : Phase I - Huan luyen tren PQA-A (reasoning-required)
  --phase 2     : Phase II - Huan luyen tren Bootstrapped PQA-U (tu dong bootstrap neu thieu)
  --phase final : Final Phase - Fine-tune tren PQA-L
  --phase all   : Chay tuan tu ca 3 phase theo Multi-phase Schedule
"""

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer

from src.bootstrap import default_bootstrapped_path, run_bootstrapping
from src.dataset import build_bow_vocab, build_train_val_dataloaders, validate_bow_vocab
from src.engine import TrainConfig, fit_stage
from src.model import BioBERTForPubMedQA, resolve_checkpoint_file
from src.utils import (
    DEFAULT_PRETRAINED_DIR,
    get_device,
    load_json,
    normalize_path,
    release_cuda_memory,
    require_float,
    require_int,
    save_json,
    set_seed,
    setup_logger,
)


@dataclass(frozen=True)
class PhaseConfig:
    name: str
    train_data_path: Path
    val_data_path: Optional[Path]
    output_dir: Path
    epochs: int


def _resolve_init_weights(candidates: List[Path], fallback: str) -> str:
    for path in candidates:
        if path.is_file():
            return str(path)
    return fallback


def _validate_args(args: argparse.Namespace) -> TrainConfig:
    require_int(args.fold, "--fold", min_value=0)
    require_int(args.bow_min_freq, "--bow_min_freq", min_value=1)
    if args.bow_max_vocab_size is not None:
        require_int(args.bow_max_vocab_size, "--bow_max_vocab_size", min_value=1)
    require_float(args.bow_beta, "--bow_beta", min_value=0.0)
    for flag_name, val in (
        ("--epochs_phase1", args.epochs_phase1),
        ("--epochs_phase2", args.epochs_phase2),
        ("--epochs_final", args.epochs_final),
    ):
        require_int(val, flag_name, min_value=1)

    return TrainConfig(
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        warmup_ratio=args.warmup_ratio,
    )


def _resolve_bow_vocab(
    args: argparse.Namespace,
    data_root: Path,
    ckpt_root: Path,
    logger: logging.Logger,
) -> Optional[Dict[str, int]]:
    if not args.use_bow:
        return None

    saved_vocab_path = ckpt_root / "bow_vocab.json"
    if args.phase not in {"1", "all"} and saved_vocab_path.is_file():
        logger.info(f"Dang nap tu dien BoW da luu tai: {saved_vocab_path}")
        return validate_bow_vocab(load_json(saved_vocab_path), source=str(saved_vocab_path))

    vocab_source = data_root / "pqaa_train_set.json"
    if not vocab_source.is_file():
        vocab_source = data_root / f"pqal_fold{args.fold}" / "train_set.json"

    max_vocab_size = args.bow_max_vocab_size
    if args.dry_run and max_vocab_size is None:
        max_vocab_size = 2000

    logger.info(f"Dang xay dung tu dien BoW tu: {vocab_source}")
    bow_vocab = build_bow_vocab(
        vocab_source,
        min_freq=args.bow_min_freq,
        max_vocab_size=max_vocab_size,
        max_samples=500 if args.dry_run else None,
    )
    if not bow_vocab:
        raise ValueError(
            f"Tu dien BoW rong voi bow_min_freq={args.bow_min_freq} tren {vocab_source}."
        )
    save_json(bow_vocab, saved_vocab_path, indent=2)
    logger.info(f"Kich thuoc tu dien BoW: {len(bow_vocab)} tu (da luu tai {saved_vocab_path})")
    return bow_vocab


def train_single_phase(
    config: PhaseConfig,
    pretrained_dir: str,
    init_weights_path: str,
    tokenizer: Any,
    train_cfg: Optional[TrainConfig] = None,
    batch_size: int = 4,
    grad_accum_steps: int = 4,
    lr: float = 2e-5,
    warmup_ratio: float = 0.1,
    bow_vocab: Optional[Dict[str, int]] = None,
    bow_beta: float = 1.0,
    dry_run: bool = False,
    device: Optional[torch.device] = None,
    logger: Optional[logging.Logger] = None,
) -> Path:
    """Huan luyen 1 phase va luu checkpoint dat metric cao nhat."""
    require_int(config.epochs, "config.epochs", min_value=1)
    bow_beta = require_float(bow_beta, "bow_beta", min_value=0.0)
    cfg = train_cfg or TrainConfig(
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        lr=lr,
        warmup_ratio=warmup_ratio,
    )

    pretrained_path = normalize_path(pretrained_dir, name="pretrained_dir")
    init_path = normalize_path(init_weights_path, name="init_weights_path")
    resolved_init: Optional[Path] = None
    if init_path.resolve() != pretrained_path.resolve():
        resolved_init = resolve_checkpoint_file(init_path)
        if resolved_init is None:
            raise FileNotFoundError(f"Khong tim thay checkpoint khoi tao tai: {init_weights_path}")

    log = logger or setup_logger("PubMedQA")
    resolved_device = device or get_device(log)

    log.info(f"========== BAT DAU {config.name.upper()} ==========")
    log.info(f"Du lieu train    : {config.train_data_path}")
    log.info(f"Trong so khoi tao: {resolved_init or init_weights_path}")
    log.info(f"Thu muc luu      : {config.output_dir}")

    use_bow = bool(bow_vocab)
    train_loader, val_loader = build_train_val_dataloaders(
        train_data=config.train_data_path,
        tokenizer=tokenizer,
        batch_size=cfg.batch_size,
        mode="reasoning_required",
        val_data=config.val_data_path,
        use_bow=use_bow,
        bow_vocab=bow_vocab,
        max_train_samples=60 if dry_run else None,
        max_val_samples=20 if dry_run else None,
        pin_memory=(resolved_device.type == "cuda"),
    )

    model: Optional[BioBERTForPubMedQA] = None
    try:
        model = BioBERTForPubMedQA(
            pretrained_model_path=pretrained_dir,
            num_labels=3,
            use_bow=use_bow,
            bow_vocab_size=len(bow_vocab) if bow_vocab else 0,
            beta=bow_beta,
        )
        if resolved_init is not None:
            model.load_checkpoint(resolved_init)
        model.to(resolved_device)

        best_checkpoint_path = config.output_dir / "best_model.pt"
        fit_stage(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=config.epochs,
            train_cfg=cfg,
            device=resolved_device,
            stage_name=config.name,
            logger=log,
            save_checkpoint_path=best_checkpoint_path,
        )
        log.info(f"========== HOAN TAT {config.name.upper()} ==========\n")
        return best_checkpoint_path
    finally:
        del model
        release_cuda_memory(resolved_device)


def _ensure_bootstrapped_data(
    args: argparse.Namespace,
    pseudo_path: Path,
    train_cfg: TrainConfig,
    tokenizer: Any,
    device: torch.device,
    logger: logging.Logger,
) -> Path:
    should_bootstrap = (
        args.force_bootstrap
        or not pseudo_path.is_file()
        or (args.dry_run and args.bootstrapped_path is None)
    )
    if not should_bootstrap:
        return pseudo_path

    reason = (
        "Chay lai theo yeu cau (--force_bootstrap / --dry_run)"
        if pseudo_path.is_file()
        else f"Chua tim thay file pseudo-label tai {pseudo_path}"
    )
    logger.info(f"{reason}. Dang chay Bootstrapping truoc khi vao Phase 2...")
    return run_bootstrapping(
        pretrained_path=args.pretrained_dir,
        data_dir=args.data_dir,
        fold=args.fold,
        output_pseudo_path=pseudo_path,
        train_cfg=train_cfg,
        dry_run=args.dry_run,
        seed=args.seed,
        tokenizer=tokenizer,
        device=device,
        logger=logger,
    )


def _build_phase_config(
    phase_key: str,
    args: argparse.Namespace,
    data_root: Path,
    ckpt_root: Path,
    pseudo_path: Path,
    phase_ckpts: Dict[str, Path],
) -> Tuple[PhaseConfig, str]:
    if phase_key == "1":
        cfg = PhaseConfig(
            name="Phase_1_PQAA",
            train_data_path=data_root / "pqaa_train_set.json",
            val_data_path=data_root / "pqaa_dev_set.json",
            output_dir=ckpt_root / "phase1",
            epochs=1 if args.dry_run else args.epochs_phase1,
        )
        return cfg, args.pretrained_dir

    if phase_key == "2":
        cfg = PhaseConfig(
            name="Phase_2_PQAU",
            train_data_path=pseudo_path,
            val_data_path=None,
            output_dir=ckpt_root / "phase2",
            epochs=1 if args.dry_run else args.epochs_phase2,
        )
        return cfg, _resolve_init_weights([phase_ckpts["1"]], args.pretrained_dir)

    cfg = PhaseConfig(
        name="Final_Phase_PQAL",
        train_data_path=data_root / f"pqal_fold{args.fold}" / "train_set.json",
        val_data_path=data_root / f"pqal_fold{args.fold}" / "dev_set.json",
        output_dir=ckpt_root / "final_phase",
        epochs=2 if args.dry_run else args.epochs_final,
    )
    return cfg, _resolve_init_weights([phase_ckpts["2"], phase_ckpts["1"]], args.pretrained_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-phase Training cho PubMedQA (BioBERT)")
    parser.add_argument(
        "--phase",
        type=str,
        default="final",
        choices=["1", "2", "final", "all"],
        help="Phase can chay",
    )
    parser.add_argument("--fold", type=int, default=0, help="Fold cua PQA-L (0..9)")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--pretrained_dir", type=str, default=DEFAULT_PRETRAINED_DIR)
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    parser.add_argument("--bootstrapped_path", type=str, default=None)
    parser.add_argument(
        "--force_bootstrap",
        action="store_true",
        help="Chay lai Bootstrapping ngay ca khi file pseudo-label da ton tai",
    )
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size (mac dinh 4 cho 4GB VRAM)")
    parser.add_argument("--grad_accum_steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Ty le warmup steps")
    parser.add_argument("--use_bow", action="store_true", help="Bat nhanh phu tro BoW (Additional Supervision)")
    parser.add_argument("--bow_min_freq", type=int, default=5, help="Tan suat toi thieu cho tu dien BoW")
    parser.add_argument(
        "--bow_max_vocab_size",
        type=int,
        default=None,
        help="Gioi han kich thuoc tu dien BoW (mac dinh: khong gioi han)",
    )
    parser.add_argument("--bow_beta", type=float, default=1.0, help="Trong so beta cua L_BoW")
    parser.add_argument("--epochs_phase1", type=int, default=2)
    parser.add_argument("--epochs_phase2", type=int, default=2)
    parser.add_argument("--epochs_final", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true", help="Chay thu nhanh tren tap nho (luu vao trash/)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_cfg = _validate_args(args)
    data_root = normalize_path(args.data_dir, name="data_dir")
    normalize_path(args.pretrained_dir, name="pretrained_dir")
    ckpt_root = (
        Path("./trash/dry_run/checkpoints")
        if args.dry_run
        else normalize_path(args.checkpoint_dir, name="checkpoint_dir")
    )
    pseudo_path = (
        normalize_path(args.bootstrapped_path, name="bootstrapped_path")
        if args.bootstrapped_path is not None
        else default_bootstrapped_path(data_root, fold=args.fold, dry_run=args.dry_run)
    )

    logger = setup_logger("PubMedQA")
    set_seed(args.seed)
    device = get_device(logger)
    if args.dry_run:
        logger.info("[Dry-Run] Ket qua tam se duoc luu trong ./trash/dry_run/ de bao ve checkpoint that.")

    bow_vocab = _resolve_bow_vocab(args, data_root, ckpt_root, logger)
    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_dir)

    phase_ckpts: Dict[str, Path] = {
        "1": ckpt_root / "phase1" / "best_model.pt",
        "2": ckpt_root / "phase2" / "best_model.pt",
    }
    last_saved_ckpt: Optional[Path] = None

    phases_to_run = ["1", "2", "final"] if args.phase == "all" else [args.phase]
    for phase_key in phases_to_run:
        if phase_key == "2":
            pseudo_path = _ensure_bootstrapped_data(
                args=args,
                pseudo_path=pseudo_path,
                train_cfg=train_cfg,
                tokenizer=tokenizer,
                device=device,
                logger=logger,
            )

        phase_cfg, init_weights = _build_phase_config(
            phase_key=phase_key,
            args=args,
            data_root=data_root,
            ckpt_root=ckpt_root,
            pseudo_path=pseudo_path,
            phase_ckpts=phase_ckpts,
        )
        last_saved_ckpt = train_single_phase(
            config=phase_cfg,
            pretrained_dir=args.pretrained_dir,
            init_weights_path=init_weights,
            tokenizer=tokenizer,
            train_cfg=train_cfg,
            bow_vocab=bow_vocab,
            bow_beta=args.bow_beta,
            dry_run=args.dry_run,
            device=device,
            logger=logger,
        )
        phase_ckpts[phase_key] = last_saved_ckpt

    logger.info(f"[OK] Quy trinh hoan tat thanh cong! Checkpoint cuoi cung: {last_saved_ckpt}")


if __name__ == "__main__":
    main()
