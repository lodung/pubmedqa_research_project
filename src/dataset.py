"""
src/dataset.py - Xu ly va nap du lieu PubMedQA cho PyTorch.
Ho tro ca 2 che do theo bai bao Jin et al. (2019):
  1. reasoning_required: (Question, Context) -> yes/no/maybe
  2. reasoning_free: (Question, Long Answer) -> yes/no/maybe
"""

from collections import Counter
from collections.abc import Mapping
from itertools import islice
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src.utils import LABEL2ID, load_json, require_int

VALID_MODES = ("reasoning_required", "reasoning_free")
_BOW_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize_bow_words(text: str) -> List[str]:
    """Tach tu don gian cho nhanh phu tro Bag-of-Words."""
    return _BOW_TOKEN_PATTERN.findall((text or "").lower())


def load_pubmedqa_raw_data(
    data_path_or_dict: Union[str, Path, Dict[str, Any]],
) -> Dict[str, Any]:
    """Nap du lieu PubMedQA tu file JSON hoac dict va dam bao dinh dang JSON object."""
    if isinstance(data_path_or_dict, (str, Path)):
        raw_data = load_json(data_path_or_dict)
    elif isinstance(data_path_or_dict, dict):
        raw_data = data_path_or_dict
    else:
        raise ValueError("data_path_or_dict phai la duong dan (str/Path) hoac dict.")

    if not isinstance(raw_data, dict):
        raise ValueError(
            f"Du lieu PubMedQA phai la JSON object (dict), nhan duoc: {type(raw_data).__name__}."
        )
    return raw_data


def validate_bow_vocab(bow_vocab: Any, source: str = "bow_vocab") -> Dict[str, int]:
    """Dam bao tu dien BoW khac rong va anh xa duy nhat, lien tuc vao 0..N-1."""
    if not isinstance(bow_vocab, Mapping) or not bow_vocab:
        raise ValueError(f"{source} phai la dict khac rong.")

    validated: Dict[str, int] = {}
    for token, idx in bow_vocab.items():
        if not isinstance(token, str) or not token or isinstance(idx, bool) or not isinstance(idx, int):
            raise ValueError(f"{source} chua cap (token, index) khong hop le: {token!r} -> {idx!r}")
        validated[token] = idx

    if set(validated.values()) != set(range(len(validated))):
        raise ValueError(
            f"{source} phai anh xa duy nhat va lien tuc vao [0, {len(validated) - 1}]."
        )
    return validated


def _extract_long_answer(info: Dict[str, Any], pmid: Any) -> str:
    long_answer = info.get("LONG_ANSWER")
    if long_answer is None:
        return ""
    if not isinstance(long_answer, str):
        raise ValueError(f"LONG_ANSWER cua PMID {pmid!r} phai la str hoac None.")
    return long_answer


def build_bow_vocab(
    data_path_or_dict: Union[str, Path, Dict[str, Any]],
    min_freq: int = 5,
    max_vocab_size: Optional[int] = None,
    max_samples: Optional[int] = None,
) -> Dict[str, int]:
    """Xay dung tu dien Bag-of-Words tu truong LONG_ANSWER trong tap huan luyen."""
    require_int(min_freq, "min_freq", min_value=1)
    if max_vocab_size is not None:
        require_int(max_vocab_size, "max_vocab_size", min_value=1)
    if max_samples is not None:
        require_int(max_samples, "max_samples", min_value=0)

    raw_data = load_pubmedqa_raw_data(data_path_or_dict)
    items = islice(raw_data.items(), max_samples) if max_samples is not None else raw_data.items()

    counts: Counter = Counter()
    for pmid, info in items:
        if not isinstance(info, dict):
            raise ValueError(f"Du lieu cua PMID {pmid!r} phai la dict.")
        counts.update(tokenize_bow_words(_extract_long_answer(info, pmid)))

    filtered = [(tok, freq) for tok, freq in counts.most_common() if freq >= min_freq]
    if max_vocab_size is not None:
        filtered = filtered[:max_vocab_size]
    return {tok: idx for idx, (tok, _) in enumerate(filtered)}


class PubMedQADataset(Dataset):
    """PyTorch Dataset cho PubMedQA."""

    def __init__(
        self,
        data_path_or_dict: Union[str, Path, Dict[str, Any]],
        tokenizer: Any,
        mode: str = "reasoning_required",
        max_length: int = 512,
        padding: bool = True,
        use_bow: bool = False,
        bow_vocab: Optional[Dict[str, int]] = None,
        max_samples: Optional[int] = None,
    ):
        if mode not in VALID_MODES:
            raise ValueError(f"Che do khong hop le: {mode!r}. Chi ho tro {VALID_MODES}.")
        require_int(max_length, "max_length", min_value=1)
        if max_samples is not None:
            require_int(max_samples, "max_samples", min_value=0)

        self.tokenizer = tokenizer
        self.mode = mode
        self.max_length = max_length
        self.padding = padding
        self.use_bow = use_bow
        self.bow_vocab = validate_bow_vocab(bow_vocab) if use_bow else {}

        raw_data = load_pubmedqa_raw_data(data_path_or_dict)
        items = islice(raw_data.items(), max_samples) if max_samples is not None else raw_data.items()

        self.instances: List[Dict[str, Any]] = []
        for pmid, info in items:
            if not isinstance(info, dict):
                raise ValueError(f"Du lieu cua PMID {pmid!r} phai la dict.")
            self.instances.append(
                {
                    "pmid": str(pmid),
                    "question": info.get("QUESTION") or "",
                    "contexts": info.get("CONTEXTS") or [],
                    "long_answer": _extract_long_answer(info, pmid),
                    "final_decision": info.get("final_decision"),
                }
            )

    def __len__(self) -> int:
        return len(self.instances)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.instances[idx]
        question = str(item["question"]).strip()

        if self.mode == "reasoning_required":
            contexts = item["contexts"]
            second_text = (
                " ".join(str(c) for c in contexts if c is not None).strip()
                if isinstance(contexts, list)
                else str(contexts).strip()
            )
        else:
            second_text = item["long_answer"].strip()

        encoding = self.tokenizer(
            text=question,
            text_pair=second_text,
            max_length=self.max_length,
            padding="max_length" if self.padding else False,
            truncation="only_second",
            return_tensors="pt",
        )

        sample: Dict[str, Any] = {
            "pmid": item["pmid"],
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }
        if "token_type_ids" in encoding:
            sample["token_type_ids"] = encoding["token_type_ids"].squeeze(0)

        decision = item["final_decision"]
        if decision is None:
            label_id = -1
        elif isinstance(decision, str) and decision in LABEL2ID:
            label_id = LABEL2ID[decision]
        else:
            raise ValueError(
                f"Nhan final_decision khong hop le cho PMID {item['pmid']}: {decision!r}"
            )
        sample["label"] = torch.tensor(label_id, dtype=torch.long)

        if self.use_bow:
            bow_target = torch.zeros(len(self.bow_vocab), dtype=torch.float)
            for token in set(tokenize_bow_words(item["long_answer"])):
                token_idx = self.bow_vocab.get(token)
                if token_idx is not None:
                    bow_target[token_idx] = 1.0
            sample["bow_target"] = bow_target

        return sample


class PubMedQACollator:
    """Dynamic padding collator giup moi batch chi pad theo chuoi dai nhat trong batch."""

    def __init__(self, pad_token_id: int = 0):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not batch:
            raise ValueError("Khong the collate batch rong.")

        collated: Dict[str, Any] = {
            "pmid": [item["pmid"] for item in batch],
            "input_ids": pad_sequence(
                [item["input_ids"] for item in batch],
                batch_first=True,
                padding_value=self.pad_token_id,
            ),
            "attention_mask": pad_sequence(
                [item["attention_mask"] for item in batch],
                batch_first=True,
                padding_value=0,
            ),
            "label": torch.stack([item["label"] for item in batch]),
        }
        if "token_type_ids" in batch[0]:
            collated["token_type_ids"] = pad_sequence(
                [item["token_type_ids"] for item in batch],
                batch_first=True,
                padding_value=0,
            )
        if "bow_target" in batch[0]:
            collated["bow_target"] = torch.stack([item["bow_target"] for item in batch])
        return collated


def create_dataloader(
    dataset: PubMedQADataset,
    batch_size: int,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    """Tao DataLoader voi dynamic padding collator tu tokenizer cua dataset."""
    require_int(batch_size, "batch_size", min_value=1)
    require_int(num_workers, "num_workers", min_value=0)

    pad_token_id = getattr(dataset.tokenizer, "pad_token_id", 0)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=PubMedQACollator(pad_token_id=0 if pad_token_id is None else pad_token_id),
    )


def build_train_val_dataloaders(
    train_data: Union[str, Path, Dict[str, Any]],
    tokenizer: Any,
    batch_size: int,
    mode: str = "reasoning_required",
    val_data: Optional[Union[str, Path, Dict[str, Any]]] = None,
    use_bow: bool = False,
    bow_vocab: Optional[Dict[str, int]] = None,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    pin_memory: bool = False,
    max_length: int = 512,
    num_workers: int = 0,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Tao cap (train_loader, val_loader) dung chung cho moi giai doan huan luyen."""
    if val_data is not None and not isinstance(val_data, (str, Path, dict)):
        raise ValueError("val_data phai la duong dan (str/Path), dict hoac None.")

    train_ds = PubMedQADataset(
        data_path_or_dict=train_data,
        tokenizer=tokenizer,
        mode=mode,
        max_length=max_length,
        padding=False,
        use_bow=use_bow,
        bow_vocab=bow_vocab,
        max_samples=max_train_samples,
    )
    if len(train_ds) == 0:
        raise ValueError("Tap du lieu huan luyen rong (0 mau).")

    train_loader = create_dataloader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    val_loader: Optional[DataLoader] = None
    has_val = isinstance(val_data, dict) or (
        isinstance(val_data, (str, Path))
        and bool(str(val_data).strip())
        and Path(val_data).is_file()
    )
    if has_val and val_data is not None:
        val_ds = PubMedQADataset(
            data_path_or_dict=val_data,
            tokenizer=tokenizer,
            mode=mode,
            max_length=max_length,
            padding=False,
            use_bow=use_bow,
            bow_vocab=bow_vocab,
            max_samples=max_val_samples,
        )
        if len(val_ds) > 0:
            val_loader = create_dataloader(
                val_ds,
                batch_size=max(batch_size * 2, 8),
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )

    return train_loader, val_loader


def stratified_split_pubmedqa(
    data_path_or_dict: Union[str, Path, Dict[str, Any]],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Chia phan tang (stratified) tap PubMedQA thanh (train_dict, val_dict) theo final_decision."""
    if isinstance(val_ratio, bool) or not isinstance(val_ratio, (int, float)) or not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio phai nam trong (0.0, 1.0), nhan duoc: {val_ratio!r}")

    raw_data = load_pubmedqa_raw_data(data_path_or_dict)
    by_label: Dict[Any, List[str]] = {}
    for pmid, info in raw_data.items():
        if not isinstance(info, dict):
            raise ValueError(f"Du lieu cua PMID {pmid!r} phai la dict.")
        by_label.setdefault(info.get("final_decision"), []).append(pmid)

    rng = random.Random(seed)
    train_data: Dict[str, Any] = {}
    val_data: Dict[str, Any] = {}
    for pmids in by_label.values():
        shuffled = list(pmids)
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * val_ratio))) if len(shuffled) >= 2 else 0
        for pmid in shuffled[:n_val]:
            val_data[pmid] = raw_data[pmid]
        for pmid in shuffled[n_val:]:
            train_data[pmid] = raw_data[pmid]

    return train_data, val_data


if __name__ == "__main__":
    from transformers import AutoTokenizer
    from src.utils import DEFAULT_PRETRAINED_DIR, ID2LABEL

    tok = AutoTokenizer.from_pretrained(DEFAULT_PRETRAINED_DIR)
    ds = PubMedQADataset("./data/ori_pqal.json", tok, padding=False, max_samples=2)
    batch_0 = next(iter(create_dataloader(ds, batch_size=2)))
    print(f"[Self-Test OK] Samples={len(ds)} | Batch shape={batch_0['input_ids'].shape} | "
          f"Label0={ID2LABEL[ds[0]['label'].item()]}")
