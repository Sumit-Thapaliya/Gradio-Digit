import gradio as gr
import numpy as np
import joblib
from PIL import Image
from pathlib import Path

MODEL_PATH = Path(__file__).with_name("digit_model.joblib")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}. "
        "Place digit_model.joblib beside app.py."
    )

model = joblib.load(MODEL_PATH)

print("MNIST model loaded successfully!")


def preprocess(image):
    if image is None:
        raise ValueError("Please draw or upload a digit.")

    if isinstance(image, dict):
        image = image.get("composite")
        if image is None:
            raise ValueError("The canvas is empty. Please draw a digit.")

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image)

    gray = np.array(image.convert("L"))

    if gray.min() > 200:
        raise ValueError("The canvas is empty. Please draw a digit.")

    if gray.max() - gray.min() < 20:
        raise ValueError("No clear digit detected. Please try again.")

    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    if border.mean() > 127:
        gray = 255 - gray

    ys, xs = np.nonzero(gray > 40)
    if len(xs) == 0:
        raise ValueError("No clear digit detected. Please try again.")

    crop = Image.fromarray(gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    w, h = crop.size
    scale = 20 / max(w, h)
    crop = crop.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))),
        Image.LANCZOS
    )

    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(crop, ((28 - crop.width) // 2, (28 - crop.height) // 2))

    arr = np.array(canvas).astype(np.float32) / 255.0
    return arr.reshape(1, 784)


def predict(image):
    try:
        processed = preprocess(image)

        probabilities = model.predict_proba(processed)[0]
        top_indices = np.argsort(probabilities)[-3:][::-1]

        results = {
            str(model.classes_[i]): float(probabilities[i])
            for i in top_indices
        }

        return results, "Prediction completed successfully!"

    except ValueError as e:
        return {}, str(e)

    except Exception as e:
        return {}, f"Could not process this input: {e}"


drawing_interface = gr.Interface(
    fn=predict,
    inputs=gr.Sketchpad(
        type="numpy",
        label="Draw a digit (0–9)"
    ),
    outputs=[
        gr.Label(num_top_classes=3, label="Top 3 Predictions"),
        gr.Textbox(label="Status")
    ],
    title="Draw a Digit",
    description="Draw a handwritten digit and let the SVM model predict it."
)


upload_interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(
        type="pil",
        label="Upload a handwritten digit"
    ),
    outputs=[
        gr.Label(num_top_classes=3, label="Top 3 Predictions"),
        gr.Textbox(label="Status")
    ],
    title="Upload a Digit",
    description="Upload an image containing one handwritten digit."
)


app = gr.TabbedInterface(
    [drawing_interface, upload_interface],
    ["Draw Digit", "Upload Image"]
)


if __name__ == "__main__":
    app.launch()