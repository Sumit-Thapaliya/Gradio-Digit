# Draw-a-Digit Web App

**SkillMe Machine Learning Internship – Week 3**

A simple web application built with Python and Gradio that predicts handwritten digits (0–9) using a machine learning model trained on the MNIST dataset.

## Features

- Draw a digit directly on the sketchpad.
- Upload an image of a handwritten digit.
- Display the top 3 prediction results.
- Preprocess images into grayscale, 28×28 pixels, and normalized pixel values.
- Handle empty canvas and invalid image inputs.

## Technologies Used

- Python
- Gradio
- Scikit-learn
- NumPy
- Pillow
- Joblib
- MNIST Dataset

## Project Structure

```text
Gradio App/
│
├── app.py
├── digit_model.joblib
├── Gradio_App.ipynb
├── requirements.txt
└── README.md
```

## Installation and Setup

1. Clone or download this project.
2. Open the project folder in a terminal.
3. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

4. Install the required packages:

```bash
pip install -r requirements.txt
```

5. Run the application:

```bash
python app.py
```

6. Open the local URL displayed in the terminal.

## Model

The application uses an SVM classifier trained on a subset of the MNIST handwritten digit dataset. The trained model is saved as `digit_model.joblib` and loaded when the application starts.

## Testing

The application can be tested by drawing digits on the sketchpad or uploading handwritten digit images. Real-world accuracy is evaluated using 20 handwritten digit samples.

## Internship Task

**Week 3 – Draw-a-Digit Web A# Draw-a-Digit Web App

A Gradio web app that recognises handwritten digits (0–9). Users can draw a digit on a sketchpad or upload an image, and the app shows the top three predictions with their probabilities.

The model is an SVM trained on a subset of MNIST: 10,000 images, with 8,000 used for training.

## Features

- Draw a digit on a sketchpad, or upload a photo of one
- Top-3 predictions with probabilities
- The digit is cropped and centred the way MNIST digits are before prediction
- Clear messages for an empty canvas, a faint or unclear image, or a file that can't be read
- The model is loaded once at startup, not on every prediction

## Results

| Measure | Result |
|---|---|
| MNIST test accuracy (2,000 held-out images) | 95.70% |
| Real-world accuracy (20 hand-drawn digits) | [X]/20 = [Y]% |

**Most-confused digit pairs (MNIST test set):** [digit A] → [digit B], [digit C] → [digit D]

**Real-world errors:** [e.g. "a 4 predicted as 9"]

The gap between MNIST and hand-drawn accuracy comes from differences in style, stroke thickness and position. MNIST digits are clean, centred and a fixed size. Hand-drawn digits vary more.

## Project Structurepp with Gradio**

Part of the SkillMe Machine Learning Internship.