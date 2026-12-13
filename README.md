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

| Vị trí | Vai trò |
| --- | --- |
| `prepare.py`, `tokenizer.py`, `dataset.py` | Chia dữ liệu, mã hóa ký tự và tạo mẫu next-token. |
| `model.py`, `train.py` | Định nghĩa GPT và vòng lặp huấn luyện. |
| `evaluate.py`, `generate.py` | Đo validation loss và sinh văn bản từ checkpoint. |
| `data/` | Chứa dữ liệu gốc và dữ liệu đã xử lý trên máy. |
| `experiments/`, `runs/` | Lưu cấu hình và ghi chú trong Git. Checkpoint và log từng lần chạy nằm trong `runs/`. |

1. Chia corpus thành hai đoạn train và val trước khi tạo cửa sổ. Tạo vocabulary
   từ train và ánh xạ ký tự ngoài vocabulary sang `<unk>`.
2. Kiểm tra cặp `x`, `y` trên chuỗi nhỏ. Với `[A, B, C, D]` và context 3,
   `x = [A, B, C]`, `y = [B, C, D]`.
3. Kiểm tra causal mask và thử overfit một batch trước khi chạy toàn bộ corpus.
4. Ghi validation loss và sinh mẫu từ checkpoint được chọn. Dùng kết quả để chọn
   một thay đổi cho lượt tiếp theo.

Cấu hình giả định nằm trong
[`001_char_gpt/config.toml`](experiments/001_char_gpt/config.toml).
