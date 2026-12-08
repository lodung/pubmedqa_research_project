# PubMedQA: tái hiện BioBERT multi-phase fine-tuning (Jin et al., EMNLP 2019)

Repo này dựa trên mã nguồn gốc của [PubMedQA](https://github.com/pubmedqa/pubmedqa) và bổ sung notebook
[`pubmedqa_biobert_colab.ipynb`](pubmedqa_biobert_colab.ipynb) để dựng lại từ đầu Mục 4 của bài báo, nhằm **kiểm chứng Bảng 5**:
BioBERT, multi-phase, có Additional Supervision (A.S.) đạt **68.08% Accuracy / 52.72% Macro-F1** trên 500 mẫu test của PQA-L.

Notebook chạy trọn gói trên Google Colab (cũng chạy được trên máy có GPU), tự lưu kết quả từng giai đoạn để chạy tiếp khi bị ngắt.

---

## Mục lục

1. [Chuẩn bị dữ liệu](#1-chuẩn-bị-dữ-liệu)
2. [Chạy notebook](#2-chạy-notebook)
3. [Cấu hình (`CONFIG`)](#3-cấu-hình-config)
4. [Các luồng chạy (`SCHEDULE`)](#4-các-luồng-chạy-schedule)
5. [Chi tiết luồng multi-phase](#5-chi-tiết-luồng-multi-phase)
6. [Cấu trúc notebook](#6-cấu-trúc-notebook)
7. [Lưu trạng thái, chạy tiếp và kết quả đầu ra](#7-lưu-trạng-thái-chạy-tiếp-và-kết-quả-đầu-ra)
8. [Số liệu bài báo dùng để đối chiếu](#8-số-liệu-bài-báo-dùng-để-đối-chiếu)
9. [Đánh giá, hiệu năng con người, trích dẫn (README gốc)](#9-đánh-giá-hiệu-năng-con-người-trích-dẫn-readme-gốc)
10. [Những điểm tác giả không công bố, phải tự chọn](#10-những-điểm-tác-giả-không-công-bố-phải-tự-chọn)

---

## 1. Chuẩn bị dữ liệu

| Tập | Nguồn | Số mẫu |
|---|---|---|
| PQA-L (có nhãn chuyên gia) | có sẵn trong `./data/ori_pqal.json` | 1.000 |
| PQA-U (chưa gán nhãn) | [tải tại đây](https://drive.google.com/open?id=1RsGLINVce-0GsDkCLDuLZmoLuzfmoCuQ), lưu thành `data/ori_pqau.json` | 61.249 |
| PQA-A (gán nhãn tự động) | [tải tại đây](https://drive.google.com/open?id=15v1x6aQDlZymaHGP7cZJZZYFfeJt2NdS), lưu thành `data/ori_pqaa.json` | 211.269 |

Chia tập bằng script chính thức:

```bash
cd preprocess
python split_dataset.py pqaa   # -> data/pqaa_train_set.json, data/pqaa_dev_set.json
python split_dataset.py pqal   # -> data/test_set.json, data/test_ground_truth.json, data/pqal_fold0..9/{train,dev}_set.json
```

Không có code chính thức để chia PQA-U; notebook dùng nguyên `ori_pqau.json`.

Sau bước này, thư mục `data/` cần có đủ các file mà notebook đọc:

```
data/
├── pqaa_train_set.json      # PQA-A train  (Phase I, θ_B1)
├── pqaa_dev_set.json        # PQA-A dev    (chọn epoch Phase I, θ_B1)
├── ori_pqau.json            # PQA-U        (gán nhãn giả)
├── test_set.json            # 500 mẫu test của PQA-L
├── test_ground_truth.json   # nhãn test
└── pqal_fold0..9/
    ├── train_set.json       # 450 mẫu
    └── dev_set.json         # 50 mẫu
```

Các file dữ liệu lớn không được đưa lên GitHub, cần tải và chia lại theo các bước trên.

---

## 2. Chạy notebook

### 2.1. Trên Google Colab (khuyến nghị)

1. Chép cả thư mục dự án (gồm `data/` đã chia ở Mục 1) lên Google Drive tại `MyDrive/pubmedqa_research_project`.
2. Mở `pubmedqa_biobert_colab.ipynb` bằng Colab, chọn **Runtime → Change runtime type → GPU** (T4 là đủ).
3. **Chạy thử:** trong ô cấu hình (ô code đầu tiên) đặt `"DRY_RUN": True`, rồi *Run all*. Pipeline chạy hết mọi giai đoạn trên vài chục mẫu trong vài phút, kết quả lưu riêng vào `checkpoints_jin2019/dry_run`.
4. **Chạy thật:** đặt lại `"DRY_RUN": False` và *Run all*.
5. Nếu Colab ngắt kết nối: mở lại và *Run all*. Giai đoạn đã xong được bỏ qua; Phase I (dài nhất) chạy tiếp từ bước đã lưu gần nhất.

Ô đầu tiên tự mount Drive và tự cài `transformers`, `scikit-learn` nếu thiếu.

### 2.2. Trên máy cá nhân

Cần Python 3.9+, `torch` (bản CUDA), `transformers`, `scikit-learn`, `numpy`, `tqdm`, `jupyter`.

```bash
pip install torch transformers scikit-learn numpy tqdm jupyter
jupyter notebook pubmedqa_biobert_colab.ipynb
```

Khi không ở Colab, notebook lấy thư mục hiện tại làm `PROJECT_DIR`. Có thể đổi bằng biến môi trường:

| Biến môi trường | Ý nghĩa | Mặc định |
|---|---|---|
| `PUBMEDQA_PROJECT_DIR` | thư mục gốc chứa `data/`, nơi ghi checkpoint và kết quả | `/content/drive/MyDrive/pubmedqa_research_project` (Colab) hoặc `.` |
| `PUBMEDQA_DATA_DIR` | thư mục dữ liệu | `<PROJECT_DIR>/data` |
| `PUBMEDQA_MODEL` | tên mô hình trên Hugging Face | `dmis-lab/biobert-v1.1` |
| `PUBMEDQA_DRY_RUN` | đặt `1` để bật `DRY_RUN` | tắt |

Không có GPU thì notebook chạy trên CPU, chỉ hợp với `DRY_RUN`.

### 2.3. Chạy nhiều thí nghiệm (cả Bảng 5)

Mỗi lần *Run all* chạy **một** cấu hình `SCHEDULE` × `USE_AS` × `SEED`. Để có đủ 10 ô của Bảng 5, đổi hai biến này trong `CONFIG` rồi chạy lại. Các giai đoạn dùng chung (Phase I, θ_B1, nhãn giả PQA-U của từng fold) được tái sử dụng giữa các cấu hình nếu cấu hình liên quan không đổi, nên các lần chạy sau nhanh hơn nhiều.

Thứ tự gợi ý để tận dụng cache:

1. `multi_phase` + `USE_AS=True` (tạo Phase I, θ_B1, nhãn giả)
2. `phase1_final`, `phase2_final`, `single_phase` với `USE_AS=True`
3. `final_only` với `USE_AS=True`
4. Lặp lại cả 5 lịch với `USE_AS=False` (Phase I được huấn luyện lại vì có/không A.S. là hai mô hình khác nhau; θ_B1 và nhãn giả dùng lại vì bootstrapping luôn có β = 0)

Muốn chạy nhanh 1 fold để xem xu hướng: đặt `"FOLDS": [0]`.

---

## 3. Cấu hình (`CONFIG`)

Toàn bộ thiết lập nằm trong dict `CONFIG` ở ô code đầu tiên. Các mục bài báo không công bố được đánh dấu `[TỰ CHỌN]` (xem [Mục 10](#10-những-điểm-tác-giả-không-công-bố-phải-tự-chọn)).

| Nhóm | Khoá | Mặc định | Ghi chú |
|---|---|---|---|
| Đường dẫn | `DATA_DIR` | `<PROJECT_DIR>/data` | |
| | `CKPT_DIR` | `<PROJECT_DIR>/checkpoints_jin2019` | checkpoint + `results.json`, nằm trên Drive để chạy tiếp được |
| | `OUTPUT_DIR` | `<PROJECT_DIR>/outputs_jin2019` | file dự đoán + báo cáo |
| | `TMP_DIR` | `/content/tmp_ckpt` | trọng số tạm của θ_B2 (ổ local, xoá sau khi dùng) |
| Mô hình | `MODEL_NAME` | `dmis-lab/biobert-v1.1` | |
| Thí nghiệm | `SCHEDULE` | `multi_phase` | `multi_phase` \| `phase1_final` \| `phase2_final` \| `final_only` \| `single_phase` |
| | `USE_AS` | `True` | bật Additional Supervision |
| | `FOLDS` | `0..9` | 10-fold CV của PQA-L |
| A.S. | `BOW_BETA` | `1.0` | hệ số β trong `L = L_QA + β·L_BoW` |
| | `BOW_VOCAB` | `wordpiece` | `wordpiece` (từ điển BioBERT) hoặc `word` (từ đơn từ long answer PQA-A) |
| | `BOW_WORD_MIN_FREQ`, `BOW_WORD_MAX_VOCAB` | `5`, `10000` | chỉ dùng khi `BOW_VOCAB = "word"` |
| Tối ưu | `MAX_LEN` | `512` | chỉ cắt vế thứ hai (context / long answer) |
| | `LR` | `2e-5` | AdamW, lịch tuyến tính có warmup |
| | `BATCH_SIZE` × `GRAD_ACCUM` | `16 × 1` | tự đổi theo VRAM: < 5 GB → 4×4, 5–10 GB → 8×2 (giữ batch hiệu dụng 16) |
| | `EVAL_BATCH_SIZE` | `64` | |
| | `WARMUP_RATIO`, `WEIGHT_DECAY`, `MAX_GRAD_NORM`, `DROPOUT` | `0.1`, `0.01`, `1.0`, `0.1` | |
| | `EPOCHS` | xem dưới | số epoch từng giai đoạn |
| | `SELECT_METRIC` | `macro_f1` | tiêu chí chọn epoch trên dev (`macro_f1` hoặc `accuracy`) |
| Bootstrapping | `PSEUDO_MAX_SIZE` | `None` | `None` = tập con lớn nhất còn giữ tỷ lệ PQA-L |
| | `PSEUDO_VAL_RATIO` | `0.1` | tách val phân tầng từ PQA-U đã gán nhãn giả |
| | `SEED` | `42` | |
| Vận hành | `SAVE_EVERY_STEPS` | `1500` | lưu trạng thái giữa epoch (chỉ giai đoạn dài hơn ngưỡng này) |
| | `KEEP_FOLD_WEIGHTS` | `False` | xoá trọng số Phase II / Final của fold sau khi đã lưu xác suất test |
| | `FORCE` | `False` | `True`: huấn luyện lại mọi giai đoạn |
| | `DRY_RUN` | `False` | chạy thử toàn pipeline trên dữ liệu rút gọn |

Số epoch mặc định (`EPOCHS`):

| Khoá | Giai đoạn | Epoch |
|---|---|---|
| `phase1` | Phase I trên PQA-A (~200k mẫu) | 1 |
| `boot_pqaa` | θ_B1 trên PQA-A (reasoning-free) | 1 |
| `boot_pqal` | θ_B2 trên PQA-L fold (reasoning-free) | 10 |
| `phase2` | Phase II trên PQA-U bootstrapped | 1 |
| `final` | Final trên PQA-L fold (450 mẫu) | 10 |
| `single` | Single-phase (PQA-A + PQA-U + PQA-L) | 1 |

Khi `DRY_RUN = True`: chỉ chạy fold 0, mỗi giai đoạn 1 epoch (Final 2 epoch), dữ liệu rút gọn (PQA-A train 64, dev 32, PQA-U 200, PQA-L train 48, dev 50, test 64 mẫu), mọi kết quả ghi vào thư mục con `dry_run/`.

---

## 4. Các luồng chạy (`SCHEDULE`)

Ký hiệu: θ0 = BioBERT gốc; **RR** (reasoning-required) = đầu vào `[CLS] question [SEP] context [SEP]`; **RF** (reasoning-free) = `[CLS] question [SEP] long answer [SEP]`. Mọi luồng đều kết thúc bằng Final trên PQA-L theo 10-fold CV, đánh giá trên cùng 500 mẫu test.

| `SCHEDULE` | Luồng | Bảng 5 (A.S. / không A.S.) |
|---|---|---|
| `final_only` | θ0 → **Final** (PQA-L, RR) | 57.28 / 56.98 Acc |
| `phase1_final` | θ0 → **Phase I** (PQA-A, RR) → **Final** | 67.24 / 66.90 Acc |
| `phase2_final` | θ0 → **Phase II** (PQA-U bootstrapped, RR) → **Final** | 66.44 / 66.08 Acc |
| `multi_phase` | θ0 → **Phase I** → **Phase II** → **Final** | **68.08** / 67.66 Acc |
| `single_phase` | θ0 → huấn luyện 1 lần trên PQA-A + PQA-U bootstrapped + PQA-L train của fold → test | 66.66 / 66.44 Acc |

Các luồng `phase2_final`, `multi_phase`, `single_phase` cần nhãn giả PQA-U, nên chạy thêm nhánh Bootstrapping (θ_B1 → θ_B2 → gán nhãn) trước.

```
                          ┌───────────── Bootstrapping (β = 0, RF) ─────────────┐
                          │ θ0 ─PQA-A─▶ θ_B1 ─PQA-L fold k─▶ θ_B2 ─▶ nhãn giả PQA-U │
                          └──────────────────────────┬──────────────────────────┘
                                                     ▼
 multi_phase :  θ0 ─PQA-A (RR)─▶ θ_I ─PQA-U bootstrapped (RR)─▶ θ_II ─PQA-L fold k (RR)─▶ θ_F ─▶ test
 phase1_final:  θ0 ─PQA-A (RR)─▶ θ_I ───────────────────────────────PQA-L fold k (RR)─▶ θ_F ─▶ test
 phase2_final:  θ0 ──────────────────PQA-U bootstrapped (RR)─▶ θ_II ─PQA-L fold k (RR)─▶ θ_F ─▶ test
 final_only  :  θ0 ──────────────────────────────────────────────────PQA-L fold k (RR)─▶ θ_F ─▶ test
 single_phase:  θ0 ─(PQA-A + PQA-U bootstrapped + PQA-L fold k, RR)─────────────────────▶ θ_F ─▶ test
```

---

## 5. Chi tiết luồng multi-phase

Lịch `multi_phase` (mặc định) đi qua mọi giai đoạn. Với mỗi fold k = 0..9:

| Bước | Hàm | Công thức | Dữ liệu train / chọn epoch | Đầu vào | β | Kết quả lưu | Đối chiếu |
|---|---|---|---|---|---|---|---|
| 1. Phase I | `ensure_phase1()` | Eq. 1 | PQA-A train / PQA-A dev | RR | `BOW_BETA` nếu `USE_AS` | `phase1_{as\|noas}_s{seed}.pt` (dùng chung mọi fold) | Bảng 6 |
| 2. θ_B1 | `ensure_theta_b1()` | Eq. 2 | PQA-A train / PQA-A dev | RF | 0 | `theta_B1_s{seed}.pt` (dùng chung) | Bảng 7, Eq. 2 |
| 3. θ_B2 | `ensure_pseudo_labels(k)` | Eq. 3 | PQA-L fold k train (450) / dev (50), khởi tạo từ θ_B1 | RF | 0 | trọng số tạm trong `TMP_DIR`, xoá sau bước 4 | Bảng 7, Eq. 3 (test RF) |
| 4. Gán nhãn giả | `select_pseudo_labels()` | Eq. 4 | θ_B2 dự đoán toàn bộ PQA-U | RF | | `bootstrap_s{seed}/pqau_pseudo_fold{k}.json` | |
| 5. Phase II | `ensure_phase2(k)` | Eq. 5 | PQA-U bootstrapped (90% train / 10% val phân tầng), khởi tạo từ θ_I | RR | `BOW_BETA` nếu `USE_AS` | `{run}/fold{k}/phase2.pt` | Bảng 8 |
| 6. Final | `run_final(k)` | Eq. 6 | PQA-L fold k train (450) / dev (50), khởi tạo từ θ_II | RR | `BOW_BETA` nếu `USE_AS` | `{run}/fold{k}/test_probs.json` | |
| 7. Báo cáo | `report()` | | trung bình 10 fold trên test | | | `outputs_jin2019/` | Bảng 5 |

Chi tiết từng bước:

- **Mô hình** (`PubMedQAModel`): BioBERT → biểu diễn `[CLS]` qua pooler → dropout → đầu QA tuyến tính 3 lớp (yes / no / maybe), softmax + cross-entropy. Khi bật A.S. có thêm đầu BoW tuyến tính dự đoán vector nhị phân "token nào có trong long answer", loss BCE trung bình trên N từ: `L = L_QA + β·L_BoW` (Mục 4.2).
- **Chọn checkpoint:** sau mỗi epoch đánh giá trên tập dev / val, giữ epoch có `SELECT_METRIC` cao nhất (hoà thì lấy loss thấp hơn). Tập test không tham gia chọn mô hình.
- **Gán nhãn giả (Eq. 4):** với mỗi lớp, xếp các mẫu PQA-U mà θ_B2 dự đoán là lớp đó theo xác suất softmax giảm dần, rồi lấy tập con lớn nhất sao cho tỷ lệ yes / no / maybe = 55.2 / 33.8 / 11.0% như PQA-L. Thường lớp "maybe" giới hạn kích thước tập. Nếu θ_B2 không dự đoán được đủ 3 lớp thì dừng với lỗi (trừ khi `DRY_RUN`).
- **Kiểm tra dữ liệu (ô 4):** in phân bố nhãn test, các mốc majority / human, và kiểm tra train, dev của từng fold không giao nhau và không lẫn với test.

---

## 6. Cấu trúc notebook

| Ô | Tiêu đề | Nội dung |
|---|---|---|
| 0 | Giới thiệu | bảng so sánh bài báo và notebook |
| 1 | Cài đặt và cấu hình | mount Drive, cài thư viện, `CONFIG`, chọn GPU / AMP, tự chỉnh batch theo VRAM |
| 2 | Tiện ích chung | seed, ghi JSON an toàn, metric (giống `evaluation.py`), `results.json`, dấu vân tay cấu hình |
| 3 | Dữ liệu | nạp các tập PubMedQA, tokenizer, nhãn BoW, collator |
| 4 | Kiểm tra dữ liệu | phân bố nhãn, majority / human baseline, kiểm tra rò rỉ giữa fold và test |
| 5 | Mô hình | BioBERT + đầu QA + đầu BoW |
| 6 | Huấn luyện / dự đoán / đánh giá | `train_stage`, `predict_probs`, lưu trạng thái giữa epoch |
| 7 | Các giai đoạn | Phase I, Bootstrapping, Phase II, Final, Single-phase |
| 8 | Chạy thí nghiệm | vòng lặp `run_fold` trên `FOLDS` |
| 9 | Báo cáo | in kết quả theo Bảng 5–8, ghi file dự đoán và báo cáo |

---

## 7. Lưu trạng thái, chạy tiếp và kết quả đầu ra

- **`results.json`** (trong `CKPT_DIR`) ghi lại mọi giai đoạn đã xong cùng một **dấu vân tay cấu hình** (hash của mô hình, lr, batch hiệu dụng, epoch, β, từ điển BoW, seed, ... và cấu hình các giai đoạn phía trước). Chạy lại thì giai đoạn có dấu vân tay khớp được bỏ qua; đổi cấu hình thì giai đoạn đó và các giai đoạn phụ thuộc được huấn luyện lại.
- **Chạy tiếp giữa epoch:** giai đoạn dài hơn `SAVE_EVERY_STEPS` bước (thường là Phase I, θ_B1 và Single-phase; Phase II nếu tập nhãn giả đủ lớn) lưu file `*.resume.pt` mỗi `SAVE_EVERY_STEPS` bước, gồm trọng số, optimizer, scheduler và vị trí batch. Thứ tự batch cố định theo (seed, epoch) nên chạy tiếp đúng chỗ.
- **Ghi file nguyên tử:** mọi file JSON và trọng số được ghi ra file tạm rồi đổi tên, không bị hỏng nếu Colab ngắt giữa chừng.

Cây thư mục sau khi chạy (`{run}` = `{SCHEDULE}_{as|noas}_s{SEED}`, ví dụ `multi_phase_as_s42`):

```
checkpoints_jin2019/
├── results.json
├── phase1_as_s42.pt                      # θ_I
├── theta_B1_s42.pt                       # θ_B1
├── bootstrap_s42/pqau_pseudo_fold{k}.json
└── multi_phase_as_s42/fold{k}/
    ├── test_probs.json                   # xác suất softmax trên 500 mẫu test
    ├── phase2.pt, final.pt               # chỉ giữ nếu KEEP_FOLD_WEIGHTS = True
outputs_jin2019/
├── predictions_multi_phase_as_s42_fold{k}.json   # {PMID: yes|no|maybe}, dùng được với evaluation.py
├── predictions_multi_phase_as_s42_ensemble.json  # gộp xác suất 10 fold (thêm, không có trong bài báo)
└── report_multi_phase_as_s42.json
```

Ô báo cáo in ra:

- Bảng 6: Phase I trên PQA-A dev
- Bảng 7: θ_B1 trên PQA-A dev (RF) và θ_B2 trên test (RF), cùng số mẫu PQA-U được gán nhãn giả mỗi fold
- Bảng 8: Phase II trên phần val của PQA-U bootstrapped
- Bảng 5: Accuracy / Macro-F1 từng fold, trung bình ± độ lệch chuẩn 10 fold, chênh lệch so với bài báo, và kết quả ensemble

Dung lượng Drive: mỗi checkpoint BioBERT khoảng 0,4–0,5 GB (có đầu BoW WordPiece thì lớn hơn một chút). Với `KEEP_FOLD_WEIGHTS = False`, mỗi cấu hình chỉ giữ θ_I, θ_B1 và các file JSON.

---

## 8. Số liệu bài báo dùng để đối chiếu

BioBERT trong Jin et al. (2019), Accuracy / Macro-F1 (%):

| Bảng | Thí nghiệm | Có A.S. | Không A.S. |
|---|---|---|---|
| 5 | Final only | 57.28 / 28.70 | 56.98 / 28.50 |
| 5 | Single-phase | 66.66 / 46.70 | 66.44 / 47.25 |
| 5 | Phase I + Final | 67.24 / 46.21 | 66.90 / 46.16 |
| 5 | Phase II + Final | 66.44 / 51.41 | 66.08 / 50.84 |
| 5 | **Multi-phase** | **68.08 / 52.72** | 67.66 / 52.41 |
| 6 | Phase I, PQA-A dev | 96.40 / 83.76 | 96.50 / 84.65 |
| 7 | Eq. 2: θ_B1, PQA-A dev (RF) | 98.28 / 93.17 | |
| 7 | Eq. 3: θ_B2, test (RF) | 80.80 / 63.50 | |
| 8 | Phase II, PQA-U bootstrapped | 81.02 / 70.04 | 80.93 / 68.84 |

Mốc tham chiếu trên test: majority 55.20 / 23.71; con người (reasoning-required) 78.00 / 72.19; con người (reasoning-free) 90.40 / 84.18.

---

## 9. Đánh giá, hiệu năng con người, trích dẫn (README gốc)

### Đánh giá và nộp kết quả

Chuẩn bị file dự đoán dạng JSON, khoá là PMID, giá trị là một trong `"yes"`, `"no"`, `"maybe"` (các file `predictions_*.json` trong `outputs_jin2019/` đã đúng định dạng này), rồi chạy:

```bash
python evaluation.py PREDICTIONS_PATH
```

Để nộp lên Leaderboard, gửi email gồm file dự đoán và mô tả ngắn hệ thống cho Qiao Jin qua [qiaojin.andy@gmail.com](mailto:qiaojin.andy@gmail.com).

### Hiệu năng con người

Sau khi chia PQA-L và có `./data/test_set.json`:

```bash
python get_human_performance.py
```

### Trích dẫn

```
@inproceedings{jin2019pubmedqa,
  title={PubMedQA: A Dataset for Biomedical Research Question Answering},
  author={Jin, Qiao and Dhingra, Bhuwan and Liu, Zhengping and Cohen, William and Lu, Xinghua},
  booktitle={Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)},
  pages={2567--2577},
  year={2019}
}
```

---

## 10. Những điểm tác giả không công bố, phải tự chọn

Bài báo mô tả kiến trúc và quy trình huấn luyện nhưng không công bố các chi tiết dưới đây. Trong `CONFIG`, các mục này được đánh dấu `[TỰ CHỌN]`. Đây là nguồn chênh lệch chính khi so kết quả tái hiện với Bảng 5.

| Không công bố | Notebook chọn | Lý do |
|---|---|---|
| Phiên bản BioBERT | `dmis-lab/biobert-v1.1` | Bài báo chỉ ghi "PubMed + PMC", tức gần với bản v1.0, nhưng v1.1 là bản chính thức trên Hugging Face. Đây là một nguồn chênh lệch có thể có. |
| β của A.S. | `1.0` | Không có thông tin |
| Từ điển BoW (N) | WordPiece của BioBERT (28.996 token) | Theo cách của Ma et al. (2018), nguồn bài báo dẫn, dùng từ điển của chính mô hình. Có tuỳ chọn `"word"` để dùng từ điển từ đơn. |
| lr, batch, warmup, max_len, dropout | `2e-5`, `16`, `10%`, `512`, `0.1` | Mặc định khi fine-tune BERT. Trên T4, batch tự chuyển thành 8×2 (batch hiệu dụng vẫn là 16). |
| Số epoch mỗi giai đoạn | Phase I 1, θ_B1 1, θ_B2 10, Phase II 1, Final 10 | Không có thông tin |
| Chọn checkpoint | Epoch có Macro-F1 cao nhất trên dev | Không có thông tin |
| Kích thước tập nhãn giả PQA-U | Lớn nhất mà vẫn giữ tỷ lệ 55.2 / 33.8 / 11.0 | Số mẫu bị giới hạn bởi lớp "maybe" |
| Tập val cho Bảng 8 | Tách phân tầng 10% từ PQA-U đã gán nhãn giả | Không có thông tin |
| θ_B2 dùng PQA-L nào | Theo từng fold (450 mẫu train) | Giữ CV chặt: dev của fold không lọt vào nhãn giả |
| Cách gộp 10 fold trên tập test | Trung bình 10 fold (± độ lệch chuẩn) | Ensemble được in thêm riêng, vì bài báo không nhắc tới ensemble |
| Seed | 1 seed (`42`) | Dev chỉ có 50 mẫu nên kết quả dao động mạnh; nên chạy thêm vài seed |
