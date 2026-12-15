# Lịch sử và hướng phát triển thí nghiệm

Tài liệu này ghi lại tiến trình từ baseline đến các cải thiện hiện tại. Mỗi
giai đoạn tách rõ thay đổi đã làm, ảnh hưởng quan sát được, điểm còn bất trắc
và hướng đi tiếp theo.

## Cây trạng thái hiện tại

```text
LLM-from-scratch
├── data/
│   ├── raw/input.txt
│   ├── config/
│   │   ├── char.toml       ── prepare tokenizer char
│   │   ├── subword.toml    ── prepare tokenizer subword
│   │   ├── word.toml
│   │   └── byte.toml
│   └── processed/
│       ├── char/           ── đã tạo lại theo blocks
│       └── subword/        ── hiện vẫn là artifact contiguous cũ
├── experiments/
│   ├── 001_char_gpt/
│   ├── 002_subword_gpt_emb/
│   ├── 003_subword_gpt_incrparam/
│   ├── 004_subword_gpt_codex/
│   ├── 005_subword_gpt_wider/
│   ├── 006_subword_gpt_stride/
│   ├── 007_char_gpt_incrparam/
│   ├── 008_char_gpt_stride/
│   ├── 009_subword_gpt_reg05/
│   └── 010_subword_gpt_blocks/
├── runs/
│   ├── <experiment_name>/
│   │   ├── best.pt
│   │   ├── history.json
│   │   └── generated.txt
│   └── plots/
├── prepare.py
├── run_experiment.py
├── tokenizer.py
├── train.py
├── generate.py
└── visualize.py
```

## Bản đồ toàn bộ cây dự án

### Nhánh học qua notebook

```text
notebook/
├── explore.ipynb
│   └── khám phá corpus và kiểm tra dữ liệu ban đầu
├── tokenizer.ipynb
│   └── token, vocabulary, encode/decode và BPE
├── data_preparation.ipynb
│   └── train/validation split và chuẩn bị dữ liệu
├── dataset.ipynb
│   └── cửa sổ next-token, stride và DataLoader
├── embedding.ipynb
│   └── ID → embedding vector
├── self-attention.ipynb
│   └── Q/K/V, causal mask và attention weights
├── layer_normalization.ipynb
│   └── LayerNorm và ổn định activation
├── residual.ipynb
│   └── residual connection và gradient flow
├── fnn.ipynb
│   └── FFN, GELU và chiều mở rộng
├── gpt.ipynb
│   └── ghép embedding, block và lm_head
├── train.ipynb
│   └── pipeline train/validation/generate
└── summary.ipynb
    └── tổng hợp kết quả học tập và thí nghiệm
```

**Ảnh hưởng:** các notebook giúp xác nhận từng thành phần trước khi ghép vào
module Python. **Bất trắc:** notebook có thể giữ output hoặc tham số cũ; không
dùng notebook làm nguồn sự thật cho so sánh experiment. **Hướng đi:** notebook
chỉ minh họa, còn kết quả chính chạy từ TOML + `run_experiment.py`.

### Nhánh source code

```text
tokenizer.py
└── split → learn vocabulary/merges → encode/decode
prepare.py
└── raw text → split → tokenizer train-only → tokens.json
dataset.py
└── token IDs → (x, y) windows → DataLoader
model.py
└── embedding input → Transformer blocks → logits
train.py
└── logits → cross entropy → optimizer → validation/checkpoint
evaluate.py
└── validation loader → mean token loss
generate.py
└── prompt → repeated next-token prediction → text
run_experiment.py
└── TOML + processed artifact → train → history/checkpoint/generation
visualize.py
└── history.json → train/validation loss plots
```

**Điểm kiểm soát:**

- `prepare.py` là nơi kiểm soát leakage và split.
- `tokenizer.py` là nơi kiểm soát vocabulary và token IDs.
- `dataset.py` là nơi kiểm soát context/stride.
- `model.py` là nơi kiểm soát architecture.
- `train.py` là nơi kiểm soát optimization và best checkpoint.
- `generate.py` là nơi kiểm soát chất lượng văn bản sau train.

Nếu thay đổi một nhánh, chỉ so sánh các run khi các nhánh còn lại giữ nguyên.

### Nhánh dữ liệu

```text
data/raw/input.txt
        │
        ├── data/config/char.toml
        │       └── data/processed/char/
        ├── data/config/subword.toml
        │       └── data/processed/subword/
        ├── data/config/word.toml
        │       └── data/processed/word/
        └── data/config/byte.toml
                └── data/processed/byte/
```

Mỗi processed directory phải chứa tokenizer và token IDs được tạo từ cùng một
lần prepare. Không dùng `tokenizer.json` của thư mục này với `tokens.json` của
thư mục khác.

### Nhánh experiment

| ID | Nhánh thay đổi | Biến chính | Bất trắc cần ghi nhớ |
| --- | --- | --- | --- |
| 001 | char baseline | character tokenizer | baseline cũ, không so trực tiếp với subword |
| 002 | subword embedding | embedding/subword setup | phụ thuộc artifact subword cụ thể |
| 003 | subword incremental | tăng dần tham số | thay đổi nhiều yếu tố, khó quy attribution |
| 004 | subword context | context 128, LR cao hơn | validation tốt nhất khoảng bước 1550 rồi overfit |
| 005 | subword wider | 384 dim, 6 blocks | overfit mạnh, train loss giảm sâu nhưng val tăng |
| 006 | subword stride | context/stride lớn hơn | run bị ngắt, chưa có kết luận hoàn chỉnh |
| 007 | char deeper | 8 blocks, hidden layers 2 | là nguồn tham khảo weight decay, không phải baseline subword |
| 008 | char stride | stride 16, weight decay 0.05 | khác tokenizer nên chỉ bê regularization |
| 009 | subword regularization | `weight_decay = 0.05` | kiểm tra riêng regularization trên subword |
| 010 | subword blocks | `split_mode = "blocks"` | chỉ hợp lệ sau khi tạo subword blocks artifact |

### Nhánh kết quả

```text
runs/<experiment_name>/
├── best.pt
│   └── checkpoint có validation loss tốt nhất
├── history.json
│   └── bằng chứng để vẽ và so sánh loss
└── generated.txt
    └── kiểm tra định tính bằng cùng prompt/temperature
```

`runs/plots/` chỉ là lớp quan sát. Nó không chứa logic train và không thể xác
nhận tokenizer nào đã tạo ra một `history.json` nếu metadata chưa được ghi vào
run.

## Giai đoạn 1 — Baseline và audit

### Đã thay đổi

- Kiểm tra khởi tạo `Linear`, attention, vòng train, generate và notebook.
- Phát hiện khởi tạo trọng số ban đầu quá lớn.
- Phát hiện notebook có nhiều lượt train nối tiếp.
- Xác định checkpoint và bước sinh văn bản chưa khép kín.

### Ảnh hưởng

- Loss ban đầu có thể cao bất thường.
- Kết quả notebook khó tái lập nếu chạy toàn bộ cell nhiều lần.
- Chưa thể đánh giá chất lượng checkpoint bằng văn bản sinh ra một cách ổn định.

### Bất trắc

- Loss cao ban đầu không chỉ do initialization; còn phụ thuộc tokenizer,
  vocabulary và phân phối train/validation.
- Notebook và module từng có cấu hình khác nhau nên các kết quả cũ không nên
  dùng làm baseline tuyệt đối.

### Hướng đi

- Dùng một config TOML và một runner terminal thống nhất.
- Ghi lại train loss, validation loss và checkpoint theo từng experiment.

## Giai đoạn 2 — Attention và model

### Đã thay đổi

- Sửa shape, causal mask và truyền `max_seq_len` xuyên suốt model.
- Dùng SDPA khi không cần attention weights.
- Sửa `num_head_dim` để thỏa:

```text
embedding_dim = num_attention_heads × num_head_dim
```

- Đổi khởi tạo `Linear` sang Xavier.

### Ảnh hưởng

- Model chạy đúng shape và causal constraint.
- Giảm việc tạo attention matrix trung gian trong forward thông thường.
- Training ổn định hơn so với initialization độ lệch chuẩn 1.

### Bất trắc

- Chưa có benchmark đầy đủ giữa attention loop cũ và implementation tối ưu trên
  mọi context length.
- SDPA chỉ được dùng khi không yêu cầu trả attention weights.

### Hướng đi

- Benchmark forward/backward theo batch, context length và số head.
- Không thay đổi architecture trong lúc đang so sánh tokenizer và regularization.

## Giai đoạn 3 — Dataset, prepare và artifact dùng chung

### Đã thay đổi

- `Dataset` chuyển IDs sang tensor một lần.
- `prepare.py` tạo `train.txt`, `validation.txt`, `tokenizer.json` và
  `tokens.json`.
- Tokenizer chỉ fit trên `train_text`, validation chỉ được encode.
- Artifact được ghi đè có chủ đích để tránh dùng nhầm dữ liệu cũ.

### Ảnh hưởng

- Các experiment có thể dùng chung token IDs.
- Không cần học lại tokenizer trong mỗi lần train.
- Thời gian train giảm vì không encode lại corpus trong mỗi run.

### Bất trắc

- Split contiguous hiện tại là:

```text
train = raw_text[:80%]
valid = raw_text[80%:]
```

- Cách này không gây tokenizer leakage, nhưng có thể tạo distribution shift:
  phần cuối corpus có thể khác phần đầu về nhân vật, cảnh và từ vựng.
- Các run dùng vocabulary khác nhau không thể so sánh trực tiếp bằng loss.

### Hướng đi

- Dùng cùng tokenizer và cùng artifact cho các run cùng nhóm.
- So sánh contiguous với block split bằng `val nats/ký tự`.
- Ghi `split_mode`, `block_size` và `split_seed` vào metadata.

## Giai đoạn 4 — BPE chunk và linked-list

### Đã thay đổi

- Giữ lại implementation BPE cũ bằng comment.
- Thêm `bpe_chunk_length` để cho phép merge qua ranh giới từ trong vùng giới
  hạn, hiện đề xuất `64`.
- Thêm implementation linked-list + hash map + heap.
- Thêm `bpe_split` theo merge rank.
- Thêm test so sánh implementation mới với implementation cũ trên corpus nhỏ.

### Ảnh hưởng

- Có thể học token như `"the "`, `"ROMEO:\n"` thay vì chỉ token trong từng
  từ riêng lẻ.
- `bpe_split` không còn áp lần lượt từng merge lên toàn bộ chunk.
- Test hiện tại xác nhận round-trip và 38 test của project đều pass.

### Bất trắc

- Linked-list cần giữ node và occurrence set cho corpus lớn, nên chi phí bộ nhớ
  vẫn cao.
- Artifact subword blocks chưa tạo thành công; artifact subword hiện tại vẫn
  là bản contiguous cũ.
- Chunk gom tham lam theo độ dài có thể làm cùng một cụm từ có ranh giới khác
  nhau tùy vị trí trong corpus.

### Hướng đi

1. Benchmark memory/time trên corpus nhỏ trước.
2. Tối ưu occurrence theo từng chunk duy nhất thay vì giữ node cho toàn bộ ký tự.
3. So sánh ba chế độ:

```text
chunk_length = None
chunk_length = 16
chunk_length = 64
```

4. Chỉ tạo lại artifact subword lớn sau khi kiểm tra memory.

## Giai đoạn 5 — Experiment và overfitting

### Đã thay đổi

- Thêm config từ `001` đến `010`.
- Thêm regularization experiment `009` với `weight_decay = 0.05`.
- Thêm experiment `010` cho block split.
- Runner lưu checkpoint tốt nhất, history và generated text.

### Kết quả đã quan sát

| Experiment | Best validation loss | Best step | Nhận xét |
| --- | ---: | ---: | --- |
| 004 | khoảng 3.5542 | khoảng 1550 | Sau đó validation tăng |
| 005 | khoảng 3.5281 | khoảng 1500 | Model rộng hơn nhưng overfit mạnh |
| 009 | Chưa chạy đầy đủ | — | Kiểm tra weight decay trên subword |
| 010 | Chưa chạy hợp lệ | — | Chờ subword blocks artifact |

### Ảnh hưởng

- Train loss tiếp tục giảm nhưng validation loss tăng sau khoảng 1500 steps.
- Tăng số block/embedding không tự động cải thiện tổng quát hóa.
- `best.pt` quan trọng hơn checkpoint cuối.

### Bất trắc

- Các run 004/005 được train trên artifact subword cũ; không nên so sánh với
  run dùng artifact blocks mới nếu tokenizer hoặc split thay đổi.
- `run_experiment.py` hiện lưu `best.pt`, nhưng phần sinh sau train vẫn dùng
  model cuối trong RAM thay vì load lại `best.pt`.

### Hướng đi

- Sửa runner để load `best.pt` trước khi tạo `generated.txt`.
- Dùng early stopping hoặc giới hạn train quanh vùng validation tốt nhất.
- So sánh bằng `best_validation_loss`, `best_step`, train/validation gap và
  văn bản sinh cùng temperature.

## Giai đoạn 6 — Visualization và tổng hợp

### Đã thay đổi

- Thêm `visualize.py`.
- Tự quét `runs/*/history.json`.
- Vẽ riêng train loss và validation loss.
- Tạo:

```text
runs/plots/train_loss.png
runs/plots/validation_loss.png
```

### Ảnh hưởng

- Có thể quan sát overfitting theo đường cong thay vì chỉ nhìn một log step.
- Các run có tên riêng nên dễ đối chiếu.

### Bất trắc

- Visualization chỉ đọc `history.json`; nó không kiểm tra tokenizer hoặc artifact
  mà run đã sử dụng.
- Nếu history được tạo từ artifact cũ, biểu đồ vẫn hợp lệ cho run đó nhưng không
  đại diện cho tokenizer mới.

### Hướng đi

- Ghi metadata tokenizer, split và config đầy đủ vào mỗi run.
- Bổ sung bảng `best_validation_loss`, `best_step` và `val_nats_per_char`.
- Sau đó mới dùng biểu đồ để chọn config tiếp theo.

## Trạng thái cần nhớ trước khi chạy tiếp

### Đã chắc chắn

- Tokenizer fit train-only.
- Không có validation leakage trực tiếp trong `prepare.py`.
- 38 test pass.
- Char artifact đã được tạo lại với block split.

### Chưa chắc chắn

- Subword artifact blocks chưa được tạo thành công.
- Linked-list BPE trên corpus lớn vẫn còn vấn đề memory/time.
- `generated.txt` hiện chưa chắc dùng checkpoint tốt nhất.
- Các run khác tokenizer/split không được so sánh trực tiếp bằng raw loss.

### Thứ tự ưu tiên tiếp theo

1. Tối ưu memory của linked-list BPE hoặc dùng bản Counter cho corpus lớn.
2. Tạo thành công `data/processed/subword` với `split_mode = "blocks"`.
3. Sửa runner load `best.pt` trước khi generate.
4. Chạy experiment `010`.
5. Ghi bảng so sánh theo validation loss và nats/ký tự.
