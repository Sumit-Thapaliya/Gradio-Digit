# Draw-a-Digit Web App

A Gradio web app that recognises handwritten digits (0–9). Draw a digit on a sketchpad or upload a photo of one, and the app shows the three most likely digits with their probabilities.

The model is an SVM (`SVC` with `probability=True`) trained on 8,000 images from the MNIST handwritten digit dataset. A further 2,000 MNIST images were held out for testing.

## Results

| Measure | Result |
|---|---|
| MNIST test accuracy (2,000 held-out images) | 95.70% |
| Real-world accuracy (20 hand-drawn digits) | 15/20 = 75% |

**Most common real-world errors:** 1 predicted as 9, 0 predicted as 7, 6 predicted as 3, 6 predicted as 5, 8 predicted as 3.

Accuracy on hand-drawn digits is lower than on MNIST. MNIST digits are clean, centred and written at a fixed size, while the hand-drawn digits varied in style, size and position.

## Real-World Test Log

Each digit was drawn in the Draw Digit tab. The top-1 prediction was recorded once and not redrawn.

| # | Drawn | Top-1 prediction | Confidence | Correct |
|---|---|---|---|---|
| 1 | 1 | 1 | 99% | Yes |
| 2 | 3 | 3 | 100% | Yes |
| 3 | 6 | 6 | 64% | Yes |
| 4 | 1 | 9 | 66% | No |
| 5 | 5 | 5 | 100% | Yes |
| 6 | 5 | 5 | 44% | Yes |
| 7 | 0 | 7 | 37% | No |
| 8 | 8 | 8 | 35% | Yes |
| 9 | 2 | 2 | 46% | Yes |
| 10 | 6 | 3 | 61% | No |
| 11 | 3 | 3 | 99% | Yes |
| 12 | 1 | 1 | 97% | Yes |
| 13 | 2 | 2 | 87% | Yes |
| 14 | 5 | 5 | 57% | Yes |
| 15 | 3 | 3 | 60% | Yes |
| 16 | 6 | 5 | 86% | No |
| 17 | 4 | 4 | 99% | Yes |
| 18 | 0 | 0 | 100% | Yes |
| 19 | 2 | 2 | 84% | Yes |
| 20 | 8 | 3 | 76% | No |

## Project Structure

```
Gradio-Digit/
├── app.py                 # Gradio app and preprocessing
├── digit_model.joblib     # Trained SVM model
├── Gradio_App.ipynb       # Training and evaluation notebook
├── requirements.txt       # Python dependencies
├── .gitignore
└── README.md
```

## Installation

Requires Python 3.10 or newer.

**1. Clone the repository**

```bash
git clone https://github.com/Sumit-Thapaliya/Gradio-Digit.git
cd Gradio-Digit
```

**2. Create and activate a virtual environment**

Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

macOS / Linux:
```bash
python -m venv venv
source venv/bin/activate
```

**3. Install the dependencies**

```bash
pip install -r requirements.txt
```

The model was trained with scikit-learn 1.6.1, which is pinned in `requirements.txt`. A different scikit-learn version can change predictions or cause a warning when the model loads.

## Usage

Start the app:

```bash
python app.py
```

Open the local URL shown in the terminal (usually `http://127.0.0.1:7860`).

- **Draw Digit:** draw one digit in black on the white canvas, then read the predictions.
- **Upload Image:** upload a photo or scan of one handwritten digit on a plain background.

If the canvas is empty or the upload isn't a usable image, the Status box explains the problem instead of crashing.

## How It Works

1. **Load:** `digit_model.joblib` is loaded once at startup. If the file is missing, the app stops with a clear message.
2. **Preprocess:** `preprocess()` converts the input to grayscale, flattens any transparency onto white, and checks that the image isn't blank. It makes the background black and the digit white (the MNIST style), crops to the digit, scales it to fit a 20×20 box, centres it in a 28×28 frame, and scales the values to 0–1 as a flat array of 784 numbers.
3. **Predict:** the SVM gives a probability for each digit, and the top three are shown.

## Testing

**MNIST:**
- Held-out test accuracy: 95.70% on 2,000 images not used for training.
- Keras MNIST test images passed through the app's `preprocess` function were predicted correctly.

**Hand-drawn digits:**
- 15 of 20 correct (75%). The full log is above.

## What I Learned

- Images are grids of pixel values, and preprocessing must match the format the model was trained on.
- Centring and scaling the digit has a large effect on accuracy, even with the same model.
- Real input is more varied than benchmark data, so a high test score doesn't guarantee good results in practice.

## Limitations

- The model was trained on 8,000 MNIST images. A larger training set may improve accuracy.
- It recognises one digit at a time.
- Accuracy drops for unusual handwriting, very thin or very thick strokes, and photos with uneven lighting or shadows.
- The real-world test used one person's handwriting and 20 digits, so the 75% figure is an estimate, not a precise measure.
