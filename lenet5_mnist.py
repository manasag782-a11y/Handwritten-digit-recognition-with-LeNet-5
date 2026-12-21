"""
Handwritten Digit Recognition using LeNet-5 (MNIST)
Case study: automatic digit recognition from scanned banking documents.

Install: pip install tensorflow numpy matplotlib scikit-learn seaborn pillow
Run:     python lenet5_mnist.py
Outputs: confusion_matrix.png, training_curves.png, sample_predictions.png,
         lenet5_mnist.keras
"""

# ---------------- Cell 1: Imports and reproducibility ----------------
import numpy as np
import matplotlib
matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---------------- Cell 2: Load MNIST ----------------
(x_train, y_train), (x_test, y_test) = mnist.load_data()
print("Train:", x_train.shape, " Test:", x_test.shape)  # (60000,28,28) (10000,28,28)

# ---------------- Cell 3: Preprocessing and normalisation ----------------
def preprocess(images):
    images = images.astype("float32") / 255.0                      # normalise to [0, 1]
    images = np.expand_dims(images, axis=-1)                       # (N, 28, 28, 1)
    images = np.pad(images, ((0, 0), (2, 2), (2, 2), (0, 0)))      # pad to 32 x 32
    return images

x_train_p = preprocess(x_train)
x_test_p = preprocess(x_test)
y_train_oh = to_categorical(y_train, 10)
y_test_oh = to_categorical(y_test, 10)
print("After preprocessing:", x_train_p.shape)                     # (60000, 32, 32, 1)

# ---------------- Cell 4: LeNet-5 architecture ----------------
def build_lenet5():
    return models.Sequential([
        layers.Input(shape=(32, 32, 1)),
        layers.Conv2D(6, kernel_size=5, activation="tanh", name="C1"),
        layers.AveragePooling2D(pool_size=2, strides=2, name="S2"),
        layers.Conv2D(16, kernel_size=5, activation="tanh", name="C3"),
        layers.AveragePooling2D(pool_size=2, strides=2, name="S4"),
        layers.Flatten(),
        layers.Dense(120, activation="tanh", name="C5"),
        layers.Dense(84, activation="tanh", name="F6"),
        layers.Dense(10, activation="softmax", name="output"),
    ], name="LeNet-5")

model = build_lenet5()
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="categorical_crossentropy",
              metrics=["accuracy"])
model.summary()  # Total params: 61,706

# ---------------- Cell 5: Training with EarlyStopping ----------------
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=3, restore_best_weights=True)

history = model.fit(
    x_train_p, y_train_oh,
    epochs=20, batch_size=128,
    validation_split=0.1,          # 54,000 train / 6,000 validation
    callbacks=[early_stop],
    verbose=2)

# ---------------- Cell 6: Evaluation (accuracy + confusion matrix) ----------------
test_loss, test_acc = model.evaluate(x_test_p, y_test_oh, verbose=0)
print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_acc*100:.2f}%")

y_prob = model.predict(x_test_p, verbose=0)
y_pred = np.argmax(y_prob, axis=1)
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print(classification_report(y_test, y_pred, digits=4))

cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix (rows = true, cols = predicted):\n", cm)

# Values to fill into the report table
epochs_trained = len(history.history["loss"])
off_diag = cm.copy()
np.fill_diagonal(off_diag, 0)
t, p = np.unravel_index(np.argmax(off_diag), off_diag.shape)
print(f"\nEpochs trained: {epochs_trained}")
print(f"Most confused pair: true {t} -> predicted {p} ({off_diag[t, p]} times)")

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=range(10), yticklabels=range(10))
plt.xlabel("Predicted digit"); plt.ylabel("True digit")
plt.title(f"LeNet-5 Confusion Matrix (accuracy = {test_acc*100:.2f}%)")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150); plt.close()

# ---------------- Cell 7: Training curves and sample predictions ----------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(history.history["accuracy"], label="train")
ax[0].plot(history.history["val_accuracy"], label="validation")
ax[0].set_title("Accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend()
ax[1].plot(history.history["loss"], label="train")
ax[1].plot(history.history["val_loss"], label="validation")
ax[1].set_title("Loss"); ax[1].set_xlabel("Epoch"); ax[1].legend()
plt.tight_layout(); plt.savefig("training_curves.png", dpi=150); plt.close()

idx = np.random.choice(len(x_test), 15, replace=False)
fig, axes = plt.subplots(3, 5, figsize=(9, 6))
for a, i in zip(axes.ravel(), idx):
    a.imshow(x_test[i], cmap="gray")
    color = "green" if y_pred[i] == y_test[i] else "red"
    a.set_title(f"True {y_test[i]} / Pred {y_pred[i]}", color=color, fontsize=9)
    a.axis("off")
plt.tight_layout(); plt.savefig("sample_predictions.png", dpi=150); plt.close()

# ---------------- Cell 8: Save the model ----------------
model.save("lenet5_mnist.keras")

# ---------------- Cell 9: Predict a digit from a scanned image ----------------
from PIL import Image

def predict_digit(image_path, model=model):
    img = Image.open(image_path).convert("L").resize((28, 28))
    arr = np.array(img)
    if arr.mean() > 127:            # dark digit on light paper -> invert
        arr = 255 - arr
    arr = preprocess(arr[np.newaxis, ...])
    probs = model.predict(arr, verbose=0)[0]
    digit, conf = int(np.argmax(probs)), float(np.max(probs))
    print(f"Predicted digit: {digit} (confidence {conf:.2%})")
    return digit, conf

# ---------------- Section 4.5: Confidence threshold (business rule) ----------------
CONF_THRESHOLD = 0.90
conf = y_prob.max(axis=1)
accepted = conf >= CONF_THRESHOLD
print(f"\nConfidence threshold {CONF_THRESHOLD}:")
print(f"  Auto-accepted: {accepted.mean()*100:.2f}% of digits, "
      f"accuracy on those = {accuracy_score(y_test[accepted], y_pred[accepted])*100:.2f}%")
print(f"  Sent to human review: {(~accepted).mean()*100:.2f}% of digits")

# Example usage on a scanned digit:
# predict_digit("my_digit.png")
