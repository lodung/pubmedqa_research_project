"""
src/model.py - Kien truc mo hinh BioBERT cho PubMedQA (Jin et al., 2019).
  - Embedding [CLS] di qua lop phan loai tuyen tinh 3 nhan (yes, no, maybe).
  - Ho tro tuy chon nhanh phu tro du doan Bag-of-Words (BoW) cho Long Answer.
  - Tong loss: L = L_QA + beta * L_BoW
"""

from collections.abc import Mapping
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Union

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

from src.utils import DEFAULT_PRETRAINED_DIR, normalize_path, require_float, require_int


def resolve_checkpoint_file(checkpoint_path: Union[str, Path]) -> Optional[Path]:
    """Tim file trong so hop le tu duong dan file hoac thu muc checkpoint."""
    path = normalize_path(checkpoint_path, name="checkpoint_path")
    if path.is_file():
        return path
    if path.is_dir():
        for candidate in ("best_model.pt", "pytorch_model.bin"):
            candidate_path = path / candidate
            if candidate_path.is_file():
                return candidate_path
    return None


class BioBERTForPubMedQA(nn.Module):
    """Mo hinh phan loai BioBERT cho PubMedQA."""

    def __init__(
        self,
        pretrained_model_path: str = DEFAULT_PRETRAINED_DIR,
        num_labels: int = 3,
        dropout_prob: float = 0.1,
        use_bow: bool = False,
        bow_vocab_size: int = 0,
        beta: float = 1.0,
    ):
        super().__init__()
        normalize_path(pretrained_model_path, name="pretrained_model_path")
        require_int(num_labels, "num_labels", min_value=1)
        dropout_prob = require_float(
            dropout_prob, "dropout_prob", min_value=0.0, max_value=1.0, strict_max=True
        )
        beta = require_float(beta, "beta", min_value=0.0)
        if use_bow:
            require_int(bow_vocab_size, "bow_vocab_size", min_value=1)

        self.num_labels = num_labels
        self.use_bow = use_bow
        self.beta = beta

        self.config = AutoConfig.from_pretrained(pretrained_model_path)
        self.bert = AutoModel.from_pretrained(pretrained_model_path, config=self.config)
        hidden_size = self.config.hidden_size

        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.qa_loss_fn = nn.CrossEntropyLoss()

        if self.use_bow:
            self.bow_classifier: Optional[nn.Linear] = nn.Linear(hidden_size, bow_vocab_size)
            self.bow_loss_fn: Optional[nn.BCEWithLogitsLoss] = nn.BCEWithLogitsLoss()
        else:
            self.bow_classifier = None
            self.bow_loss_fn = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        bow_targets: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        pooled = (
            outputs.pooler_output
            if getattr(outputs, "pooler_output", None) is not None
            else outputs.last_hidden_state[:, 0, :]
        )
        cls_output = self.dropout(pooled)
        logits = self.classifier(cls_output)

        total_loss: Optional[torch.Tensor] = None
        qa_loss: Optional[torch.Tensor] = None
        bow_loss: Optional[torch.Tensor] = None

        if labels is not None:
            valid_mask = labels >= 0
            if valid_mask.any():
                qa_loss = self.qa_loss_fn(logits[valid_mask], labels[valid_mask])
                total_loss = qa_loss

        bow_logits: Optional[torch.Tensor] = None
        if self.use_bow and self.bow_classifier is not None and self.bow_loss_fn is not None:
            bow_logits = self.bow_classifier(cls_output)
            if bow_targets is not None:
                bow_loss = self.bow_loss_fn(bow_logits, bow_targets)
                total_loss = (
                    total_loss + self.beta * bow_loss
                    if total_loss is not None
                    else self.beta * bow_loss
                )

        return {
            "loss": total_loss,
            "qa_loss": qa_loss,
            "bow_loss": bow_loss,
            "logits": logits,
            "bow_logits": bow_logits,
        }

    @staticmethod
    def _atomic_save_state_dict(state_dict: Mapping[str, Any], target_file: Path) -> None:
        if target_file.is_dir():
            raise IsADirectoryError(f"save_path tro toi thu muc thay vi file: {target_file}")
        target_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = target_file.with_name(f".{target_file.name}.tmp.{os.getpid()}")
        try:
            torch.save(state_dict, tmp_file)
            os.replace(tmp_file, target_file)
        except BaseException:
            if tmp_file.exists():
                tmp_file.unlink()
            raise

    def save_checkpoint(self, save_path: Union[str, Path]) -> Path:
        """Luu trong so mo hinh an toan (atomic) ra file (.pt/.bin) hoac thu muc."""
        target = normalize_path(save_path, name="save_path")
        if target.suffix in {".pt", ".bin", ".pth"}:
            self._atomic_save_state_dict(self.state_dict(), target)
            return target

        if target.is_file():
            raise FileExistsError(f"save_path tro toi file thay vi thu muc: {target}")
        target.mkdir(parents=True, exist_ok=True)
        model_path = target / "pytorch_model.bin"
        self._atomic_save_state_dict(self.state_dict(), model_path)
        self.config.save_pretrained(target)
        return model_path

    def load_checkpoint(
        self,
        checkpoint_path: Union[str, Path],
        device: Optional[torch.device] = None,
        strict: bool = True,
    ) -> None:
        """
        Nap trong so qua CPU RAM (tranh tang gap doi VRAM) va xu ly tuong thich nhanh BoW.
        """
        del device
        path = resolve_checkpoint_file(checkpoint_path)
        if path is None:
            raise FileNotFoundError(f"Khong tim thay checkpoint tai: {checkpoint_path}")

        loaded = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(loaded, Mapping):
            raise ValueError(f"File checkpoint khong phai state_dict hop le: {path}")
        state_dict = dict(loaded)

        if not self.use_bow:
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith("bow_classifier.")}
        elif self.bow_classifier is not None and any(
            k.startswith("bow_classifier.") for k in state_dict
        ):
            w = state_dict.get("bow_classifier.weight")
            b = state_dict.get("bow_classifier.bias")
            shapes_match = (
                getattr(w, "shape", None) == self.bow_classifier.weight.shape
                and getattr(b, "shape", None) == self.bow_classifier.bias.shape
            )
            if not shapes_match:
                print(
                    "[Model] Canh bao: Kich thuoc bow_classifier trong checkpoint khong khop; "
                    "khoi tao lai nhanh bow_classifier."
                )
                state_dict = {
                    k: v for k, v in state_dict.items() if not k.startswith("bow_classifier.")
                }

        incompatible = self.load_state_dict(state_dict, strict=False)
        missing = [k for k in incompatible.missing_keys if not k.startswith("bow_classifier.")]
        unexpected = [k for k in incompatible.unexpected_keys if not k.startswith("bow_classifier.")]
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"Checkpoint khong khop kien truc BioBERTForPubMedQA "
                f"(missing={missing}, unexpected={unexpected})."
            )
        if self.use_bow and any(k.startswith("bow_classifier.") for k in incompatible.missing_keys):
            print("[Model] Luu y: Checkpoint khong co bow_classifier; giu khoi tao moi cho nhanh BoW.")
        print(f"[Model] Da nap thanh cong trong so tu: {path}")


if __name__ == "__main__":
    test_model = BioBERTForPubMedQA(pretrained_model_path=DEFAULT_PRETRAINED_DIR, num_labels=3)
    out = test_model(
        input_ids=torch.randint(0, 1000, (2, 64)),
        attention_mask=torch.ones((2, 64), dtype=torch.long),
        labels=torch.tensor([0, 1]),
    )
    print(f"[Self-Test OK] Logits={out['logits'].shape} | Loss={out['loss'].item():.4f}")
