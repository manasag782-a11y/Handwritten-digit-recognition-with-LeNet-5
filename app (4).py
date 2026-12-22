"""
LeNet-5 Handwritten Digit Recognition - Gradio demo (working model)

Draw a digit or upload a scanned digit image; the trained LeNet-5 predicts 0-9.
Predictions below the confidence threshold are flagged for human review,
as described in Section 4.5 of the report.

Run:  python app.py        (needs lenet5_mnist.keras next to this file,
                            or set MODEL_PATH to its location)
"""
import os
import numpy as np
import gradio as gr
import tensorflow as tf
from PIL import Image

MODEL_PATH = os.environ.get("MODEL_PATH", "lenet5_mnist.keras")
model = tf.keras.models.load_model(MODEL_PATH)


def preprocess(images):
    """Same preprocessing as training: scale to [0,1], add channel, pad 28x28 -> 32x32."""
    images = images.astype("float32") / 255.0
    images = np.expand_dims(images, axis=-1)
    images = np.pad(images, ((0, 0), (2, 2), (2, 2), (0, 0)))
    return images


def to_rgb(value):
    """Accept a Sketchpad dict, numpy array or PIL image; return an RGB float array (transparency becomes white)."""
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("composite")
        if value is None:
            return None
    img = value if isinstance(value, Image.Image) else Image.fromarray(np.asarray(value).astype("uint8"))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    return np.array(img.convert("RGB"), dtype="float32")


def prepare_digit(rgb):
    """Turn a scan/drawing into an MNIST-style 28x28 image (white digit, black background, centred).

    The digit is whatever differs in colour from the background (estimated from the image border),
    so dark ink on paper, white ink on black and coloured ink on any background all work."""
    border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]])
    background = np.median(border, axis=0)
    dist = np.sqrt(((rgb - background) ** 2).sum(axis=-1))
    if dist.max() < 25:                # nothing drawn
        return None
    arr = dist / dist.max() * 255.0    # stroke strength: 0 = background, 255 = strongest ink
    arr[arr < 40] = 0                  # remove faint noise, shadows and texture
    ys, xs = np.where(arr > 0)
    if len(ys) == 0:
        return None
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]   # crop to the digit
    h, w = arr.shape
    scale = 20.0 / max(h, w)           # MNIST digits fit in a 20x20 box
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    arr = np.array(Image.fromarray(arr.astype("uint8")).resize((nw, nh), Image.LANCZOS), dtype="float32")
    canvas = np.zeros((28, 28), dtype="float32")
    top, left = (28 - nh) // 2, (28 - nw) // 2
    canvas[top:top + nh, left:left + nw] = arr
    total = canvas.sum()               # centre by centre of mass, like MNIST
    cy = (np.arange(28)[:, None] * canvas).sum() / total
    cx = (np.arange(28)[None, :] * canvas).sum() / total
    canvas = np.roll(canvas, (int(round(14 - cy)), int(round(14 - cx))), axis=(0, 1))
    return canvas


def predict(drawing, uploaded, threshold):
    rgb = to_rgb(uploaded if uploaded is not None else drawing)
    if rgb is None:
        return None, "Draw a digit or upload an image first.", None
    digit = prepare_digit(rgb)
    if digit is None:
        return None, "No digit found. Draw bigger or use a darker pen.", None
    probs = model.predict(preprocess(digit[np.newaxis, ...]), verbose=0)[0]
    top = int(np.argmax(probs))
    conf = float(probs[top])
    scores = {str(i): float(p) for i, p in enumerate(probs)}
    if conf >= threshold:
        verdict = f"## Predicted digit: {top}\nConfidence **{conf:.2%}** - auto-accepted"
    else:
        verdict = (f"## Predicted digit: {top}\nConfidence **{conf:.2%}** is below the "
                   f"{threshold:.0%} threshold - **sent to human review**")
    preview = Image.fromarray(digit.astype("uint8")).resize((140, 140), Image.NEAREST)
    return scores, verdict, preview


with gr.Blocks(title="LeNet-5 Handwritten Digit Recognition") as demo:
    gr.Markdown("# Handwritten Digit Recognition using LeNet-5\n"
                "Draw a digit (0-9) or upload a scanned digit, then press **Predict**. "
                "Model: LeNet-5 trained on MNIST, test accuracy 98.29%.")
    with gr.Row():
        with gr.Column():
            drawing = gr.Sketchpad(label="Draw a digit",
                                   brush=gr.Brush(default_size=14, colors=["#000000"],
                                                  default_color="#000000", color_mode="fixed"))
            uploaded = gr.Image(label="...or upload a scanned digit", type="numpy", image_mode="RGBA")
            threshold = gr.Slider(0.5, 0.99, value=0.90, step=0.01,
                                  label="Confidence threshold for automatic acceptance")
            with gr.Row():
                predict_btn = gr.Button("Predict", variant="primary")
                clear_btn = gr.ClearButton([drawing, uploaded])
        with gr.Column():
            verdict = gr.Markdown()
            scores = gr.Label(num_top_classes=10, label="Probability of each digit")
            preview = gr.Image(label="What the model sees (28x28)", interactive=False)
    predict_btn.click(predict, [drawing, uploaded, threshold], [scores, verdict, preview])

if __name__ == "__main__":
    demo.launch(share=bool(os.environ.get("GRADIO_SHARE")))
