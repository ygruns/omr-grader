# OMR Auto-Grader

Generate printable bubble answer sheets and grade scanned or photographed tests automatically using computer vision.

## Features

- **Sheet generator** — produces a PDF answer sheet (A4, configurable question count and columns) with your school logo
- **Answer key input** — enter the correct answers via a web UI
- **Auto-grading** — upload a photo of a filled-in sheet; OpenCV detects the bubbles and scores it instantly
- **Export** — download results as CSV

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

Python 3.9+ required.

Place your school logo at `BY-logo.png` in this directory for branded sheets.

## Usage

The app has three tabs:

1. **Generate Sheet** — pick question count and columns, download a PDF
2. **Answer Key** — select A/B/C/D for each question
3. **Grade** — upload a photo; get score, per-question breakdown, and a debug overlay

## How grading works

1. The image is binarised with Otsu thresholding
2. Contours are filtered to find rectangular answer boxes
3. Each box is split into 4 sections (A/B/C/D); the section with the most dark pixels is taken as the student's answer
4. A grid-inference pass fills in boxes that the detector missed due to shadows or folds

## Dependencies

| Package | Purpose |
|---|---|
| streamlit | Web UI |
| opencv-python | Image processing |
| numpy | Array math |
| pandas | Results table |
| reportlab | PDF generation |

## Archive

Earlier development iterations are in [`_archive/`](_archive/). `app.py` is the current canonical version.
