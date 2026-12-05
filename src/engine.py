"""
src/engine.py - Cau hinh huan luyen, optimizer/scheduler va cac vong lap train / eval / predict / fit_stage.
"""

from dataclasses import dataclass
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from src.utils import (
    ID2LABEL,
    compute_checkpoint_score,
    compute_metrics,
    get_amp_config,
    require_float,
    require_int,
)


@dataclass(frozen=True)
class TrainConfig:
    """Tap hop sieu tham so toi uu hoa dung chung giua Bootstrapping va Multi-phase."""

    batch_size: int = 4
    grad_accum_steps: int = 4
    lr: float = 2e-5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    def __post_init__(self) -> None:
        require_int(self.batch_size, "batch_size", min_value=1)
        require_int(self.grad_accum_steps, "grad_accum_steps", min_value=1)
        require_float(self.lr, "lr", min_value=0.0, strict_min=True)
        require_float(self.warmup_ratio, "warmup_ratio", min_value=0.0, max_value=1.0)
        require_float(self.weight_decay, "weight_decay", min_value=0.0)
        require_float(self.max_grad_norm, "max_grad_norm", min_value=0.0, strict_min=True)


def create_optimizer_and_scheduler(
    model: nn.Module,
    dataloader_len: int,
    lr: float = 2e-5,
    epochs: int = 1,
    grad_accum_steps: int = 1,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
) -> Tuple[torch.optim.Optimizer, Any]:
    """Khoi tao AdamW (khong ap weight_decay len bias/LayerNorm) va linear warmup scheduler."""
    require_int(dataloader_len, "dataloader_len", min_value=1)
    require_int(epochs, "epochs", min_value=1)
    cfg = TrainConfig(
        grad_accum_steps=grad_accum_steps,
        lr=lr,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
    )

    layernorm_param_ids = {
        id(param)
        for module in model.modules()
        if isinstance(module, nn.LayerNorm)
        for param in module.parameters()
    }

    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            id(param) in layernorm_param_ids
            or name == "bias"
            or name.endswith(".bias")
            or "LayerNorm" in name
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        group
        for group in (
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        )
        if group["params"]
    ]
    if not param_groups:
        raise ValueError("Model khong co tham so nao requires_grad=True.")

    optimizer = torch.optim.AdamW(param_groups, lr=cfg.lr)
    total_steps = max(1, math.ceil(dataloader_len / cfg.grad_accum_steps) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * cfg.warmup_ratio),
        num_training_steps=total_steps,
    )
    return optimizer, scheduler


def _move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    non_blocking = device.type == "cuda"
    moved: Dict[str, Any] = {
        "input_ids": batch["input_ids"].to(device, non_blocking=non_blocking),
        "attention_mask": batch["attention_mask"].to(device, non_blocking=non_blocking),
    }
    for key in ("token_type_ids", "label", "bow_target"):
        if batch.get(key) is not None:
            moved[key] = batch[key].to(device, non_blocking=non_blocking)
    return moved


def _collect_valid_predictions(
    logits: torch.Tensor,
    labels: Optional[torch.Tensor],
    all_preds: List[int],
    all_targets: List[int],
) -> None:
    if labels is None:
        return
    valid_mask = labels >= 0
    if valid_mask.any():
        all_preds.extend(torch.argmax(logits[valid_mask], dim=-1).detach().cpu().tolist())
        all_targets.extend(labels[valid_mask].detach().cpu().tolist())


def _resolve_autocast(
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
) -> Tuple[str, bool, torch.dtype]:
    if device.type != "cuda":
        return "cpu", False, torch.float32
    _, default_dtype, _ = get_amp_config(device)
    resolved_dtype = amp_dtype if amp_dtype is not None else default_dtype
    return "cuda", resolved_dtype in (torch.float16, torch.bfloat16), resolved_dtype


def _resolve_amp(
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    scaler: Optional[torch.amp.GradScaler],
) -> Tuple[bool, torch.dtype, torch.amp.GradScaler]:
    _, amp_enabled, resolved_dtype = _resolve_autocast(device, amp_dtype)
    if device.type != "cuda":
        return False, torch.float32, torch.amp.GradScaler("cpu", enabled=False)
    if scaler is not None:
        if resolved_dtype == torch.float16 and not scaler.is_enabled():
            raise ValueError("amp_dtype=torch.float16 tren CUDA yeu cau GradScaler enabled=True.")
        if resolved_dtype != torch.float16 and scaler.is_enabled():
            raise ValueError(
                f"GradScaler chi dung voi torch.float16, khong dung voi amp_dtype={resolved_dtype}."
            )
        return amp_enabled, resolved_dtype, scaler
    return (
        amp_enabled,
        resolved_dtype,
        torch.amp.GradScaler("cuda", enabled=(resolved_dtype == torch.float16)),
    )


def _forward_batch(
    model: nn.Module,
    batch: Dict[str, Any],
    device_type: str,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    include_targets: bool = True,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
        "token_type_ids": batch.get("token_type_ids"),
    }
    if include_targets:
        kwargs["labels"] = batch.get("label")
        kwargs["bow_targets"] = batch.get("bow_target")
    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=amp_enabled):
        return model(**kwargs)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    grad_accum_steps: int = 4,
    max_grad_norm: float = 1.0,
    amp_dtype: Optional[torch.dtype] = None,
    desc: str = "Training",
) -> Dict[str, float]:
    """Huan luyen 1 epoch voi Mixed Precision, Gradient Accumulation va Gradient Clipping."""
    require_int(grad_accum_steps, "grad_accum_steps", min_value=1)
    max_grad_norm = require_float(max_grad_norm, "max_grad_norm", min_value=0.0, strict_min=True)
    num_batches = len(dataloader)
    if num_batches == 0:
        raise ValueError("Training dataloader rong.")

    amp_enabled, resolved_dtype, resolved_scaler = _resolve_amp(device, amp_dtype, scaler)
    device_type = "cuda" if device.type == "cuda" else "cpu"

    model.train()
    total_loss = total_qa_loss = total_bow_loss = 0.0
    qa_batches = bow_batches = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(dataloader, desc=desc, leave=False)

    for step, raw_batch in enumerate(pbar):
        batch = _move_batch_to_device(raw_batch, device)
        window_start = (step // grad_accum_steps) * grad_accum_steps
        window_size = min(grad_accum_steps, num_batches - window_start)

        outputs = _forward_batch(model, batch, device_type, amp_enabled, resolved_dtype, True)
        loss = outputs["loss"]
        if loss is None:
            raise ValueError("Model tra ve loss=None khi huan luyen (kiem tra nhan hoac bow_target).")

        batch_loss = float(loss.detach().item())
        if not math.isfinite(batch_loss):
            raise FloatingPointError(
                f"[{desc}] Phat hien train loss khong huu han tai step {step + 1}: {batch_loss!r}"
            )

        resolved_scaler.scale(loss / window_size).backward()

        total_loss += batch_loss
        if outputs.get("qa_loss") is not None:
            total_qa_loss += float(outputs["qa_loss"].detach().item())
            qa_batches += 1
        if outputs.get("bow_loss") is not None:
            total_bow_loss += float(outputs["bow_loss"].detach().item())
            bow_batches += 1

        if ((step + 1) % grad_accum_steps == 0) or ((step + 1) == num_batches):
            if resolved_scaler.is_enabled():
                scale_before = resolved_scaler.get_scale()
                resolved_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                resolved_scaler.step(optimizer)
                resolved_scaler.update()
                step_skipped = resolved_scaler.get_scale() < scale_before
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                step_skipped = False

            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None and not step_skipped:
                scheduler.step()

        _collect_valid_predictions(outputs["logits"], batch.get("label"), all_preds, all_targets)
        pbar.set_postfix({"loss": f"{(total_loss / (step + 1)):.4f}"})

    metrics: Dict[str, float] = {"loss": total_loss / num_batches}
    if qa_batches > 0:
        metrics["qa_loss"] = total_qa_loss / qa_batches
    if bow_batches > 0:
        metrics["bow_loss"] = total_bow_loss / bow_batches
    if all_targets:
        metrics.update(compute_metrics(all_preds, all_targets))
    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
    desc: str = "Evaluating",
) -> Dict[str, float]:
    """Danh gia mo hinh tren tap validation / test."""
    if len(dataloader) == 0:
        raise ValueError("Evaluation dataloader rong.")

    device_type, amp_enabled, resolved_dtype = _resolve_autocast(device, amp_dtype)
    model.eval()
    total_loss = 0.0
    loss_batches = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    for raw_batch in tqdm(dataloader, desc=desc, leave=False):
        batch = _move_batch_to_device(raw_batch, device)
        outputs = _forward_batch(model, batch, device_type, amp_enabled, resolved_dtype, True)

        if outputs["loss"] is not None:
            batch_loss = float(outputs["loss"].item())
            if not math.isfinite(batch_loss):
                raise FloatingPointError(f"[{desc}] Phat hien eval loss khong huu han: {batch_loss!r}")
            total_loss += batch_loss
            loss_batches += 1

        _collect_valid_predictions(outputs["logits"], batch.get("label"), all_preds, all_targets)

    metrics: Dict[str, float] = {"loss": total_loss / loss_batches if loss_batches > 0 else 0.0}
    if all_targets:
        metrics.update(compute_metrics(all_preds, all_targets))
    return metrics


@torch.no_grad()
def predict(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
    desc: str = "Predicting",
) -> List[Dict[str, Any]]:
    """Chay suy luan theo batch va tra ve danh sach du doan kem do tu tin softmax."""
    device_type, amp_enabled, resolved_dtype = _resolve_autocast(device, amp_dtype)
    model.eval()
    results: List[Dict[str, Any]] = []

    for raw_batch in tqdm(dataloader, desc=desc, leave=False):
        batch = _move_batch_to_device(raw_batch, device)
        outputs = _forward_batch(model, batch, device_type, amp_enabled, resolved_dtype, False)

        logits = outputs["logits"]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Phat hien gia tri logits khong huu han khi suy luan.")
        probs = F.softmax(logits.float(), dim=-1)
        confidences, pred_ids = torch.max(probs, dim=-1)

        for pmid, pred_id, conf, prob_vec in zip(
            raw_batch["pmid"],
            pred_ids.cpu().tolist(),
            confidences.cpu().tolist(),
            probs.cpu().tolist(),
        ):
            results.append(
                {
                    "pmid": pmid,
                    "pred_id": int(pred_id),
                    "pred_label": ID2LABEL[int(pred_id)],
                    "confidence": float(conf),
                    "probs": [float(p) for p in prob_vec],
                }
            )
    return results


def fit_stage(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    epochs: int,
    train_cfg: TrainConfig,
    device: torch.device,
    stage_name: str,
    logger: logging.Logger,
    save_checkpoint_path: Optional[Path] = None,
    restore_best_in_memory: bool = False,
) -> Tuple[float, float]:
    """
    Vong lap huan luyen nhieu epoch dung chung cho ca Bootstrapping va Multi-phase:
      - Ghi log metric huan luyen / validation nhat quan.
      - Luu checkpoint tot nhat ra dia (neu co save_checkpoint_path) hoac khoi phuc tren CPU RAM.
    """
    require_int(epochs, "epochs", min_value=1)
    _, amp_dtype, scaler = get_amp_config(device)
    optimizer, scheduler = create_optimizer_and_scheduler(
        model=model,
        dataloader_len=len(train_loader),
        lr=train_cfg.lr,
        epochs=epochs,
        grad_accum_steps=train_cfg.grad_accum_steps,
        warmup_ratio=train_cfg.warmup_ratio,
        weight_decay=train_cfg.weight_decay,
    )

    best_score = (float("-inf"), float("-inf"))
    best_state_cpu: Optional[Dict[str, torch.Tensor]] = None

    for epoch in range(epochs):
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            scaler=scaler,
            grad_accum_steps=train_cfg.grad_accum_steps,
            max_grad_norm=train_cfg.max_grad_norm,
            amp_dtype=amp_dtype,
            desc=f"{stage_name} Epoch {epoch + 1}/{epochs}",
        )
        train_score = compute_checkpoint_score(train_metrics)
        logger.info(
            f"[{stage_name}] Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Train Acc: {train_metrics.get('accuracy', 0.0):.4f}"
        )

        if val_loader is not None:
            val_metrics = evaluate(
                model=model,
                dataloader=val_loader,
                device=device,
                amp_dtype=amp_dtype,
                desc=f"{stage_name} Eval",
            )
            current_score = compute_checkpoint_score(val_metrics)
            logger.info(
                f"[{stage_name}] Epoch {epoch + 1}/{epochs} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Acc: {val_metrics.get('accuracy', 0.0):.4f} | "
                f"Val Macro-F1: {val_metrics.get('macro_f1', 0.0):.4f}"
            )
        else:
            current_score = train_score

        if current_score > best_score:
            best_score = current_score
            if save_checkpoint_path is not None:
                model.save_checkpoint(save_checkpoint_path)  # type: ignore[operator]
                logger.info(
                    f" -> Da luu checkpoint tot nhat tai: {save_checkpoint_path} "
                    f"(Score: {best_score[0]:.4f}, Loss: {-best_score[1]:.4f})"
                )
            if restore_best_in_memory and epochs > 1:
                best_state_cpu = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }

    if best_state_cpu is not None:
        model.load_state_dict(best_state_cpu)
        logger.info(
            f" -> [{stage_name}] Khoi phuc trong so validation tot nhat "
            f"(Score: {best_score[0]:.4f}, Loss: {-best_score[1]:.4f})."
        )

    return best_score
