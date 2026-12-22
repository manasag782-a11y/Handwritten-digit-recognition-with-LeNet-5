# Handwritten Digit Recognition using Deep Learning (LeNet-5)

Case study for **Deep Learning** - P.E.S. College of Engineering, Mandya (CSE - AI&ML), 2026-2027.

A banking organisation wants to read handwritten digits from scanned documents automatically.
This project classifies digits 0-9 with the **LeNet-5** convolutional neural network trained on **MNIST**,
and includes a small web demo (Gradio) where you can draw or upload a digit.

## Results (10,000 MNIST test images)

| Metric | Value |
|---|---|
| Test accuracy | 98.29 % |
| Test loss | 0.0530 |
| Epochs trained | 9 in stage 1, then 7 in the final stage (best weights from epoch 4 of the final stage, early stopping) |
| Most confused pair | 9 predicted as 4 (9 times) |
| Auto-accepted at confidence >= 0.90 | 96.43 % of digits, 99.48 % accurate |

## Model

Input 32x32x1 -> C1 Conv(6@5x5, tanh) -> S2 AvgPool -> C3 Conv(16@5x5, tanh) -> S4 AvgPool
-> Flatten -> C5 Dense(120, tanh) -> F6 Dense(84, tanh) -> Dense(10, softmax). Total 61,706 parameters.
Adam (lr 0.001), categorical cross-entropy, batch size 128, up to 20 epochs, 10 % validation split,
EarlyStopping (val_loss, patience 3), seed 42.

## Files

| File | Purpose |
|---|---|
| `lenet5_mnist.py` | Loads MNIST, preprocesses, trains, evaluates (accuracy, confusion matrix), saves the model and figures |
| `app.py` | Gradio web demo: draw or upload a digit, get the prediction and a human-review flag |
| `requirements.txt` | Python packages |
| `lenet5_mnist.keras` | Trained model (add this file after training; copy it from the Drive folder) |

## How to run

```bash
pip install -r requirements.txt
python lenet5_mnist.py      # trains and creates lenet5_mnist.keras and the figures
python app.py               # opens the demo at http://127.0.0.1:7860
```

In Google Colab:

```python
!pip install -q gradio
import os
os.environ["MODEL_PATH"] = "/content/drive/MyDrive/lenet5_project/lenet5_mnist.keras"
os.environ["GRADIO_SHARE"] = "1"      # public link
%run /content/drive/MyDrive/lenet5_project/app.py
```

## Note on real scanned documents

MNIST digits are clean and already segmented. For bank documents, digits must first be segmented,
denoised and resized; `app.py` already inverts dark-ink-on-white scans and centres the digit like MNIST.
Fine-tuning on the bank's own digits is recommended before production use.
