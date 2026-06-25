# Project 4: Image Recognition (Basic)

## Overview
This project implements basic image recognition using a pre-trained deep learning model. It uses the MobileNetV2 architecture (pre-trained on ImageNet) to classify images into 1000 different categories.

## Features
- **Pre-trained Model**: Uses MobileNetV2, a state-of-the-art convolutional neural network
- **Easy to Use**: Simple command-line interface
- **Clear Output**: Displays top predictions with confidence scores
- **Sample Image Generator**: Includes a script to create test images

## Requirements
- Python 3.8 or higher
- TensorFlow 2.15.0
- Pillow 10.1.0
- NumPy 1.24.3

## Installation

1. Navigate to the project directory:
```bash
cd image_recognition_project
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Use with your own image
Run the main script and provide the path to your image:
```bash
python image_recognition.py
```
When prompted, enter the full path to your image file (e.g., `C:\path\to\your\image.jpg`).

### Option 2: Use the sample image
First, generate a sample image:
```bash
python create_sample_image.py
```

Then run the recognition:
```bash
python image_recognition.py
```
When prompted for the image path, just press Enter to use the default `sample_image.jpg`.

## Example Output
```
============================================================
Image Recognition Results for: sample_image.jpg
============================================================

Top 5 Predictions:
------------------------------------------------------------
1. red_circle
   Class ID: n12345678
   Confidence: 85.32%
------------------------------------------------------------
2. ball
   Class ID: n12345679
   Confidence: 8.45%
------------------------------------------------------------
3. sphere
   Class ID: n12345680
   Confidence: 3.21%
------------------------------------------------------------
4. toy
   Class ID: n12345681
   Confidence: 1.50%
------------------------------------------------------------
5. object
   Class ID: n12345682
   Confidence: 0.89%
------------------------------------------------------------

🎯 Most Likely: red_circle (85.32% confidence)
```

## How It Works

1. **Model Loading**: The script loads the MobileNetV2 model pre-trained on ImageNet (1.4 million images, 1000 classes)

2. **Image Preprocessing**: 
   - Loads the image using Pillow
   - Resizes to 224x224 pixels (required input size for MobileNetV2)
   - Converts to numpy array
   - Normalizes pixel values using MobileNetV2's preprocessing

3. **Prediction**: 
   - Passes the preprocessed image through the neural network
   - Obtains probability scores for all 1000 classes

4. **Decoding**: 
   - Converts numerical class IDs to human-readable labels
   - Returns the top-k predictions with confidence scores

## Key Skills Demonstrated
- Using AI/ML libraries (TensorFlow/Keras)
- Understanding pre-trained models
- Image preprocessing
- Interpreting model outputs
- Building user-friendly interfaces

## Notes
- The first run will download the MobileNetV2 model weights (~35MB) - this only happens once
- The model can recognize 1000 different object categories from the ImageNet dataset
- For best results, use clear, well-lit images with a single prominent object
- The model works best with images that match the training data distribution (natural images)

## Troubleshooting
- If you get a "ModuleNotFoundError", make sure you installed the dependencies
- If the model download fails, check your internet connection
- If predictions seem incorrect, try using a different image or ensure the object is clearly visible
