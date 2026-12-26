# Class XII AI (843): Image Classification Using Python

## What this project does
This Streamlit application accepts an image and uses the pre-trained MobileNetV2
model from TensorFlow/Keras to produce the five highest-scoring ImageNet labels.

## Important academic note
This is a working demonstration of image classification using a pre-trained model.
It is **not** a model trained from scratch on a student-created dataset. ImageNet
has a fixed vocabulary of categories, so the model may not recognise every everyday
object. Report actual tests and limitations honestly; do not invent accuracy figures.

## Requirements
- Python 3.10 or 3.11 (recommended)
- Internet connection for installing packages and downloading model weights on first run
- A modern browser

## Setup on Windows
1. Extract this ZIP file.
2. Open the extracted folder.
3. Open Command Prompt or PowerShell in this folder.
4. Create a virtual environment:

   ```bash
   py -3.11 -m venv .venv
   ```

5. Activate it:

   ```bash
   .venv\\Scripts\\activate
   ```

6. Install the dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

7. Start the application:

   ```bash
   streamlit run app.py
   ```

8. A browser tab should open. If it does not, copy the local URL shown in the terminal
   (usually http://localhost:8501) into your browser.

## Setup on macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## How to use
1. Wait for the application to open.
2. Upload a clear JPG, JPEG, PNG or WEBP photograph.
3. Click **Classify image**.
4. Record the actual top predictions and scores.
5. Repeat with different images, including images the model may find difficult.

## Files
- `app.py` — complete Python application
- `requirements.txt` — required Python packages

## Viva preparation
- AI domain: Computer Vision
- AI task: Image Classification
- Model: MobileNetV2
- Model source: TensorFlow/Keras pre-trained ImageNet weights
- Interface framework: Streamlit
- Image handling: Pillow (PIL)
- Numerical array processing: NumPy

## Troubleshooting
- If TensorFlow installation fails, check that Python 3.10 or 3.11 (64-bit) is being used.
- The first model load needs internet and can take some time.
- If the browser does not open automatically, use the localhost URL printed by Streamlit.
- Do not upload private or sensitive photographs.
