"""
src/utils.py - Cac tien ich dung chung (Validation nhe, Logging, Seed, Device/AMP, JSON I/O, Metrics).
"""

from collections.abc import Mapping
import gc
import json
import logging
import math
import random
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

# Mapping nhan chuan theo bai bao Jin et al. (2019)
LABEL2ID: Dict[str, int] = {"yes": 0, "no": 1, "maybe": 2}
ID2LABEL: Dict[int, str] = {idx: label for label, idx in LABEL2ID.items()}
PQAL_LABEL_RATIOS: Dict[str, float] = {"yes": 0.552, "no": 0.338, "maybe": 0.110}
DEFAULT_PRETRAINED_DIR: str = "./pretrained_models/biobert-v1.1"


def normalize_path(path: Union[str, Path], name: str = "path") -> Path:
    """Chuan hoa duong dan va chan gia tri None/rong/chi chua khoang trang."""
    if path is None or not str(path).strip():
        raise ValueError(f"{name} khong duoc de trong.")
    return Path(path)


def require_int(value: int, name: str, min_value: int = 1) -> int:
    """Kiem tra so nguyen >= min_value (chan kieu bool/float)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(f"{name} phai la so nguyen >= {min_value}, nhan duoc: {value!r}")
    return value


def require_float(
    value: float,
    name: str,
    min_value: float = 0.0,
    max_value: Optional[float] = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    """Kiem tra so thuc huu han trong mien hop le (chan bool/NaN/Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} phai la so thuc huu han, nhan duoc: {value!r}")
    num = float(value)
    if (num <= min_value) if strict_min else (num < min_value):
        op = ">" if strict_min else ">="
        raise ValueError(f"{name} phai {op} {min_value}, nhan duoc: {value!r}")
    if max_value is not None and ((num >= max_value) if strict_max else (num > max_value)):
        op = "<" if strict_max else "<="
        raise ValueError(f"{name} phai {op} {max_value}, nhan duoc: {value!r}")
    return num


def compute_checkpoint_score(metrics: Mapping[str, float]) -> Tuple[float, float]:
    """Tinh diem xep hang checkpoint: uu tien Macro-F1 (hoac Accuracy), hoa thi chon Loss thap hon."""
    loss = float(metrics["loss"])
    primary = float(metrics.get("macro_f1", metrics.get("accuracy", -loss)))
    if not (math.isfinite(primary) and math.isfinite(loss)):
        raise FloatingPointError(
            f"Phat hien metric/loss khong huu han: metric={primary!r}, loss={loss!r}"
        )
    return (primary, -loss)


def release_cuda_memory(device: Optional[torch.device] = None) -> None:
    """Giai phong tham chieu Python va bo nho dem CUDA VRAM giua cac giai doan."""
    gc.collect()
    if device is not None and device.type == "cuda":
        torch.cuda.empty_cache()


def setup_logger(
    name: str = "PubMedQA",
    log_file: Optional[Union[str, Path]] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Thiet lap logger chuan va tranh gan trung handler khi goi nhieu lan."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    has_stream = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in logger.handlers
    )
    if not has_stream:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = normalize_path(log_file, name="log_file")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_log = str(log_path.resolve())
        has_file = any(
            isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", None) == resolved_log
            for h in logger.handlers
        )
        if not has_file:
            file_handler = logging.FileHandler(resolved_log, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


def set_seed(seed: int = 42) -> None:
    """Co dinh random seed tren Python, NumPy va PyTorch de tai lap ket qua."""
    require_int(seed, "seed", min_value=0)
    if seed >= 2**32:
        raise ValueError(f"seed phai nam trong [0, 2**32 - 1], nhan duoc: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(logger: Optional[logging.Logger] = None) -> torch.device:
    """Xac dinh thiet bi tinh toan (CUDA GPU hoac CPU) va ghi log thong tin VRAM."""
    emit = logger.info if logger is not None else print
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        total_vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024**2)
        emit(f"[Device] Su dung GPU: {gpu_name} (Tong VRAM: {total_vram_mb:.0f} MB)")
    else:
        device = torch.device("cpu")
        emit("[Device] Canh bao: Khong tim thay CUDA, dang chay tren CPU.")
    return device


def get_amp_config(
    device: torch.device,
    enabled: bool = True,
) -> Tuple[bool, torch.dtype, torch.amp.GradScaler]:
    """
    Tra ve (amp_enabled, amp_dtype, grad_scaler) toi uu theo thiet bi.
    Uu tien bfloat16 neu GPU ho tro (khong can GradScaler), nguoc lai dung float16.
    """
    if enabled and device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, torch.amp.GradScaler("cuda", enabled=False)
        return True, torch.float16, torch.amp.GradScaler("cuda", enabled=True)
    return False, torch.float32, torch.amp.GradScaler("cpu", enabled=False)


def load_json(path: Union[str, Path]) -> Any:
    """Doc du lieu JSON UTF-8 tu file."""
    file_path = normalize_path(path, name="Duong dan file JSON")
    if not file_path.is_file():
        raise FileNotFoundError(f"Khong tim thay file JSON: {file_path}")
    with file_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: Union[str, Path], indent: int = 2) -> Path:
    """Luu du lieu JSON UTF-8 ra file, tu dong tao thu muc cha."""
    file_path = normalize_path(path, name="Duong dan luu JSON")
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
    return file_path


def compute_metrics(
    predictions: Sequence[int],
    ground_truth: Sequence[int],
) -> Dict[str, float]:
    """Tinh Accuracy va Macro-F1 theo chuan danh gia Jin et al. (2019)."""
    if len(predictions) != len(ground_truth):
        raise ValueError(
            f"Do dai predictions ({len(predictions)}) va ground_truth ({len(ground_truth)}) khong khop."
        )
    if len(ground_truth) == 0:
        raise ValueError("Khong the tinh metrics tren danh sach rong.")

    return {
        "accuracy": float(accuracy_score(ground_truth, predictions)),
        "macro_f1": float(f1_score(ground_truth, predictions, average="macro", zero_division=0)),
    }
