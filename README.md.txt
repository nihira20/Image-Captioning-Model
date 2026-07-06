# 🖼️ Image Captioning Model — Built from Scratch

A custom image captioning model built entirely from scratch using PyTorch, trained on the COCO 2014 dataset. No pretrained backbones — custom CNN encoder + LSTM decoder, end to end.

---

## 🏗️ Architecture

```
Image → EncoderCNN → Feature Vector → DecoderLSTM → Caption
```

### EncoderCNN
- 4 convolutional layers (3 → 32 → 64 → 128 → 256 channels)
- MaxPooling after each conv layer: 128×128 → 8×8
- Fully connected layer → embed_size (512)
- LayerNorm for stable training

### DecoderRNN
- Embedding layer: vocab_size → embed_size (512)
- 2-layer LSTM with dropout (0.3), hidden_size = 1024
- Linear output layer: hidden_size → vocab_size
- Image features injected as the first token of the sequence

---

## 📦 Dataset

- **COCO 2014** — `train2014` images + `captions_train2014.json`
- ~414k image-caption pairs total; trained on a **20,000 sample subset**
- Captions cleaned: lowercased, punctuation removed, extra spaces stripped
- Vocabulary built with frequency threshold ≥ 5 (words appearing fewer than 5 times mapped to `<UNK>`)

---

## ⚙️ Training Details

| Hyperparameter | Value |
|---|---|
| Embed size | 512 |
| Hidden size | 1024 |
| LSTM layers | 2 |
| Dropout | 0.3 |
| Batch size | 128 |
| Epochs | 15 |
| Optimizer | Adam (lr=3e-4) |
| LR Scheduler | StepLR (step=5, γ=0.5) |
| Loss | CrossEntropyLoss (ignores PAD) |
| Gradient clipping | max_norm=2.0 |

---

## 🗂️ Project Structure

```
image-captioning/
│
├── mini-project-2.ipynb     # Full training notebook (Kaggle)
├── README.md
```

---

## 🚀 How to Run

### On Kaggle (recommended)
1. Create a new Kaggle notebook
2. Add the [COCO Image Caption dataset](https://www.kaggle.com/datasets/nikhil7280/coco-image-caption)
3. Enable GPU (Settings → Accelerator → T4 GPU)
4. Upload and run `mini-project-2.ipynb`

### Locally
```bash
pip install torch torchvision pillow matplotlib
```
Update dataset paths in the notebook to your local COCO directory.

---

## 📊 Results

Training runs for ~1.5–2 hours on a Kaggle T4 GPU.  
Loss decreases from ~5.5 (epoch 1) to ~3.2 (epoch 15) on the 20k subset.

Example outputs after training:
```
GT  : a man riding a skateboard down a street
Pred: a man is riding a skateboard on a street

GT  : a dog sitting on a couch next to a person
Pred: a dog is sitting on a couch
```

---

## 🔑 Key Design Choices

- **No pretrained models** — CNN trained from scratch to understand the full pipeline
- **Teacher forcing** during training: ground truth tokens fed as decoder input
- **Greedy decoding** at inference: argmax at each timestep
- **LayerNorm** over BatchNorm in encoder for stability with variable batch sizes

---

## 📚 References

- [Show and Tell: A Neural Image Caption Generator](https://arxiv.org/abs/1411.4555) — Vinyals et al., 2014
- [COCO Dataset](https://cocodataset.org/)