# Interface contract (frozen Day 1; change only by team agreement)

All four workstreams code against this file. Reference constants live in
`src/data/tokenizer.py`; shapes are enforced by `tests/test_interfaces.py`.

## Conventions

- **Masks:** `True` = padding / ignore (PyTorch `key_padding_mask` convention). Everywhere.
- **Images:** float32, `[B, 1, H, W]`, values in [0, 1], **1.0 = white paper, 0.0 = ink**.
  Fixed height `H` (config, default 128); width varies, right-padded with 1.0 to the batch max.
  `image_widths: LongTensor [B]` holds each image's true (unpadded) width in pixels.
- **Tokens:** `LongTensor [B, L]`. Row = `<sos> t1 ... tn <eos> <pad>...`.
  Ids: `<pad>=0, <sos>=1, <eos>=2, <unk>=3`; real tokens start at 4.
- **Teacher forcing:** `tgt_in = tokens[:, :-1]`, `target = tokens[:, 1:]`.
  Loss = cross-entropy with `ignore_index=PAD_ID`.
- **Downsampling:** encoder total stride is 16.
  `Hf = ceil(H/16)`, `Wf = ceil(W/16)`, `S = Hf * Wf` (row-major flatten).

## Modules

| Module | Signature | Returns |
|---|---|---|
| Dataset item | `dataset[i]` | `(image [1,H,w] float, token_ids list[int])` incl. `<sos>`/`<eos>` |
| Collate | `collate_fn(items)` | `Batch(images, image_widths, tokens)` |
| Encoder (`src/models/encoder.py`) | `encoder(images, image_widths)` | `memory [B,S,d_model]`, `memory_pad_mask [B,S] bool` |
| Decoder (`src/models/decoder.py`) | `decoder(memory, memory_pad_mask, tgt_in, tgt_pad_mask)` | `logits [B,L-1,V]` |
| Model (`src/models/model.py`) | `model(images, image_widths, tokens)` | `logits [B,L-1,V]` (shifts internally) |
| Inference | `model.predict(images, image_widths, max_len=200)` | `Prediction(tokens [B,T], probs [B,T])` |

- 2D positional encoding is applied **inside the encoder**, before flattening. Output `d_model` default 256.
- `memory_pad_mask[b, i*Wf + j]` is True iff feature column `j >= ceil(image_widths[b]/16)`.
- Decoder uses causal self-attention plus cross-attention to `memory`, masked by `memory_pad_mask`.
- `predict` is greedy, stops per-row at `<eos>` (rest `<pad>`), and `probs` is the softmax
  probability of each emitted token (feeds the optional confidence analysis).
- Models are device-agnostic (no hardcoded `.cuda()`); must run on CPU, MPS and CUDA.
