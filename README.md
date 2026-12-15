# LLM-from-scratch

Dựng một LLM từ đầu bởi tnHuy

## Kiến trúc tham chiếu

Dự án lấy **GPT-2** làm kiến trúc tham chiếu: decoder-only, causal self-attention,
**Pre-LN** và FFN `Linear → GELU → Linear`. Mỗi block tính
`H = X + Attention(LN₁(X))`, rồi `Y = H + FFN(LN₂(H))`;
có LayerNorm cuối sau chuỗi block, trước lớp chiếu ra vocabulary.
Kích thước mô hình được thu nhỏ để học và thử nghiệm, không tái tạo nguyên bản GPT-2.

Trong `notebook/train.ipynb`, đặt `bias = True` hoặc `False` để bật/tắt bias
của các lớp `Linear` trong FFN và `lm_head`. `initialize(..., bias=False)` cũng
hỗ trợ lựa chọn này. Mặc định là `True`; checkpoint lưu lựa chọn để dựng lại
đúng mô hình. Tham số `beta` của LayerNorm vẫn được giữ, còn attention hiện
không có bias.

Notebook và sơ đồ hiện có minh họa **Post-LN** để học từng thành phần;
khi ghép mô hình hoàn chỉnh sẽ dùng **Pre-LN** như trên.

Tài liệu gốc trong `docs/`:

- [GPT-2 — Language Models are Unsupervised Multitask Learners](docs/gpt-2-2019.pdf),
  mục 2.3; [code chính thức](https://github.com/openai/gpt-2/blob/master/src/model.py).
- [Attention Is All You Need](docs/attention-is-all-you-need-2017.pdf),
  mục 3.1 và 3.3: Transformer gốc dùng Post-LN và FFN với ReLU.

## Mốc đầu tiên

Huấn luyện một GPT decoder-only dự đoán ký tự tiếp theo trên Tiny Shakespeare.
Các file Python hiện là khung triển khai. Bắt đầu trên CPU và cân nhắc CUDA
trên RTX 5050 ở lượt sau.

```mermaid
flowchart TD
    A[Văn bản] --> B[Chia train / val]
    B --> C[Tokenizer]
    C --> D["Cặp (x, y)"]
    D --> E[GPT]
    E --> F[Huấn luyện]
    F --> G[Validation]
    G --> H[Chỉnh cấu hình]
    H --> E
    G --> I[Checkpoint]
    I --> J[Sinh văn bản]
```

| Vị trí                                         | Vai trò                                                                                          |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------- |
| `prepare.py`, `tokenizer.py`, `dataset.py` | Chia dữ liệu, mã hóa ký tự và tạo mẫu next-token.                                        |
| `model.py`, `train.py`                       | Định nghĩa GPT và vòng lặp huấn luyện.                                                    |
| `evaluate.py`, `generate.py`                 | Đo validation loss và sinh văn bản từ checkpoint.                                            |
| `data/`                                        | Chứa dữ liệu gốc và dữ liệu đã xử lý trên máy.                                       |
| `experiments/`, `runs/`                      | Lưu cấu hình và ghi chú trong Git. Checkpoint và log từng lần chạy nằm trong `runs/`. |

1. Chia corpus thành hai đoạn train và val trước khi tạo cửa sổ. Tạo vocabulary
   từ train và ánh xạ ký tự ngoài vocabulary sang `<unk>`.
2. Kiểm tra cặp `x`, `y` trên chuỗi nhỏ. Với `[A, B, C, D]` và context 3,
   `x = [A, B, C]`, `y = [B, C, D]`.
3. Kiểm tra causal mask và thử overfit một batch trước khi chạy toàn bộ corpus.
4. Ghi validation loss và sinh mẫu từ checkpoint được chọn. Dùng kết quả để chọn
   một thay đổi cho lượt tiếp theo.

Các config trong `experiments/` chỉ mô tả mô hình, dataset window, train,
generation và thư mục output. Corpus và tokenizer được chuẩn bị một lần bằng
các config trong `data/config/`, sau đó dùng chung cho các thí nghiệm để bảo
đảm kết quả có thể so sánh được. Checkpoint được lưu theo mẫu
`runs/<experiment_name>/<checkpoint_name>`.

Cấu hình giả định nằm trong
[`001_char_gpt/config.toml`](experiments/001_char_gpt/config.toml).

Lịch sử thay đổi, ảnh hưởng, bất trắc và hướng đi theo từng giai đoạn được ghi
trong [`docs/EXPERIMENT_TIMELINE.md`](docs/EXPERIMENT_TIMELINE.md).

## Chạy bằng terminal

Kích hoạt môi trường ảo từ thư mục gốc dự án:

```powershell
cd E:\ExtendProject\LLM-from-scratch
.\.venv\Scripts\Activate.ps1
```

### Kiểm tra code

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Chuẩn bị dữ liệu lần đầu

Mỗi bộ token chỉ cần tạo một lần. Ví dụ bộ ký tự:

```powershell
\.venv\Scripts\python.exe prepare.py `
  --config data/config/char.toml
```

Artifact được ghi vào `data/processed/char/`:

```text
tokenizer.json
tokens.json
train.txt
validation.txt
```

Sau khi các file này đã tồn tại, không cần chạy lại `prepare.py` cho mỗi thí
nghiệm.

### Chạy thí nghiệm char

Runner mặc định load artifact từ `data/processed/char/`:

```powershell
.\.venv\Scripts\python.exe run_experiment.py `
  --config experiments/001_char_gpt/config.toml
```

### Chạy thí nghiệm với bộ token khác

Ví dụ chạy subword sau khi đã chuẩn bị bộ token tương ứng:

```powershell
.\.venv\Scripts\python.exe prepare.py `
  --config data/config/subword.toml

.\.venv\Scripts\python.exe run_experiment.py `
  --config experiments/002_subword_gpt/config.toml `
  --processed-dir data/processed/subword
```

### Kết quả

Với `char-gpt-01`, kết quả nằm tại:

```text
runs/char-gpt-01/
├── best.pt          # Checkpoint có validation loss tốt nhất
├── history.json     # Train loss và validation loss theo step
└── generated.txt    # Văn bản sinh sau khi train
```

Tên thư mục lấy từ `[output].experiment_name` trong config, nên mỗi thí
nghiệm có thư mục kết quả riêng và không ghi đè checkpoint của thí nghiệm khác.

### Vẽ và so sánh loss

`visualize.py` tự quét tất cả `runs/*/history.json` và tạo riêng hai biểu đồ:

```powershell
.\.venv\Scripts\python.exe visualize.py `
  --runs-dir runs `
  --output-dir runs/plots
```

Kết quả:

```text
runs/plots/train_loss.png
runs/plots/validation_loss.png
runs/plots/validation_summary.png
```

Trong Python, có thể dùng riêng từng hàm:

```python
from visualize import load_histories, plot_train_loss, plot_validation_loss

histories = load_histories("runs")
plot_train_loss(histories, "runs/plots/train_loss.png")
plot_validation_loss(histories, "runs/plots/validation_loss.png")
```

## Kết luận thực nghiệm

Phần này được chốt từ các artifact đang có trong repository tại thời điểm
ghi tài liệu. Nguồn chính là `runs/*/history.json`, được đọc bởi
[`visualize.py`](visualize.py), cùng metadata trong
`data/processed/` (mỗi bộ có `tokens.json`). Hai biểu đồ dưới đây được sinh trực tiếp bằng
lệnh `python visualize.py`, không phải ảnh minh họa thủ công:

- [Train loss](runs/plots/train_loss.png)
- [Validation loss](runs/plots/validation_loss.png)
- [Best validation và mức tăng cuối run](runs/plots/validation_summary.png)

### Những gì dữ liệu hiện tại chứng minh

| Nhận định | Kết luận kiểm chứng | Bằng chứng nguồn |
| --- | --- | --- |
| Các run subword có đáy validation gần nhau | Đúng trong nhóm run đã ghi: best validation khoảng `4.0036–4.1984`. Tuy nhiên `003`–`006` dùng cấu hình/số step lịch sử khác nhau, nên đây là dấu hiệu về trần dữ liệu, chưa phải chứng minh nhân quả. | [`runs/subword-gpt-02-8k-em256-ctx64-lr3e4/history.json`](runs/subword-gpt-02-8k-em256-ctx64-lr3e4/history.json), [`runs/subword-gpt-03-10Kstep-ctx128-stide32-btch32/history.json`](runs/subword-gpt-03-10Kstep-ctx128-stide32-btch32/history.json), [`runs/subword-gpt-04-ctx128-lr4e4/history.json`](runs/subword-gpt-04-ctx128-lr4e4/history.json), [`runs/subword-gpt-05-wider-6blk/history.json`](runs/subword-gpt-05-wider-6blk/history.json), [`runs/subword-gpt-06-stride24-temp08/history.json`](runs/subword-gpt-06-stride24-temp08/history.json) |
| Mô hình subword overfit | Đúng ở nhiều run: validation tăng lại trong khi train tiếp tục giảm. Ví dụ `subword-gpt-02` kết thúc ở `7.3157` so với best `4.0161`; `subword-gpt-05` kết thúc ở `4.8833` so với best `4.1108`. | [`validation_summary.png`](runs/plots/validation_summary.png), các `history.json` tương ứng |
| Word-level đã sao chép văn bản | Có bằng chứng mạnh ở artifact sinh: prefix dài `132` ký tự của `generated.txt` xuất hiện nguyên vẹn trong corpus raw. Đây là dấu hiệu memorization, không nên gọi là chất lượng sinh tốt. | [`runs/word-gpt-02-8k-em256-ctx64-lr3e4/generated.txt`](runs/word-gpt-02-8k-em256-ctx64-lr3e4/generated.txt), [`data/raw/`](data/raw/), [`012_word_gpt/config.toml`](experiments/012_word_gpt/config.toml) |
| Loss token phải quy về nats/ký tự | Đúng về phương pháp: tokenizer tạo số token khác nhau cho cùng số ký tự. Hiện README không dùng loss token để xếp hạng chéo tokenizer nếu artifact lineage không khớp; cần tính `loss * validation_tokens / validation_chars` trên cùng run và đúng `tokens.json`. | [`data/processed/`](data/processed), [`evaluate.py`](evaluate.py) |
| Val loss không đủ để đánh giá sinh văn bản | Đúng. Cần đọc mẫu, đo OOV và đo copy/memorization; `generated.txt` đã được lưu riêng cho từng run để audit. | [`generate.py`](generate.py), [`runs/`](runs) |

### Những gì chưa được phép kết luận

- Chưa đủ bằng chứng để khẳng định “vocab lớn thì luôn overfit sớm hơn”. Các run byte,
  char, subword và word hiện không đồng nhất về số step, split và artifact; riêng
  `word` đang có `3.365` token `<unk>` ở validation theo
  [`data/processed/word/tokens.json`](data/processed/word/tokens.json).
- Chưa đủ bằng chứng cho chênh lệch `~0.35` giữa split liền mạch và split block.
  `data/processed/char/tokens.json` hiện ghi `split_mode = blocks`, nhưng
  `data/processed/subword/tokens.json` chưa có artifact block tương ứng. Vì vậy
  [`subword-gpt-10-blocks-reg05/history.json`](runs/subword-gpt-10-blocks-reg05/history.json)
  không được dùng làm thí nghiệm split độc lập; số liệu của nó đang trùng
  `subword-gpt-09`.
- “Bậc thang” trong train loss chỉ được diễn giải chắc chắn là hiệu ứng epoch khi
  history có trường `epoch`. Các history cũ chỉ có `step`; biểu đồ hiện dùng step
  fallback và đã ghi chú điều này trên trục biểu đồ. Các run mới cần dùng history
  do [`train.py`](train.py) ghi với `epoch`.

### Chuẩn so sánh cuối cùng

Để có kết luận chặt chẽ hơn, mọi run cần dùng cùng một `tokens.json`, cùng split,
cùng `max_steps = 3000`, sau đó báo cáo đồng thời:

1. best validation loss và validation loss cuối;
2. validation nats/ký tự;
3. số `<unk>`/OOV;
4. tỉ lệ đoạn sinh trùng corpus và mẫu sinh từ `best.pt`.

Do đó, kết luận cuối của repo là: **trên corpus nhỏ hiện tại, subword đã chạm một
vùng loss validation tương tự nhau và bị giới hạn rõ bởi memorization/dữ liệu;
kiến trúc lớn hơn hoặc đổi learning rate chưa tạo ra cải thiện bền vững.** Đây là
kết luận có điều kiện trên các artifact đã lưu, không phải tuyên bố về mọi corpus
hay mọi tokenizer.
