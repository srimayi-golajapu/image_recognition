import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import os


class ImageRecognizer:
    def __init__(self):
        """Initialize the pre-trained MobileNetV2 model."""
        print("Loading pre-trained MobileNetV2 model...")
        self.model = MobileNetV2(weights='imagenet')
        print("Model loaded successfully!")
    
    def preprocess_image(self, image_path):
        """Load and preprocess the image for the model."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        # Load image and resize to 224x224 (MobileNetV2 input size)
        img = image.load_img(image_path, target_size=(224, 224))
        
        # Convert to array
        img_array = image.img_to_array(img)
        
        # Expand dimensions to match model input shape (batch_size, height, width, channels)
        img_array = np.expand_dims(img_array, axis=0)
        
        # Preprocess the image (normalize pixel values)
        img_array = preprocess_input(img_array)
        
        return img_array
    
    def predict(self, image_path, top_k=5):
        """
        Predict the class of an image.
        
        Args:
            image_path: Path to the image file
            top_k: Number of top predictions to return
            
        Returns:
            List of tuples (class_name, description, confidence_score)
        """
        try:
            # Preprocess the image
            img_array = self.preprocess_image(image_path)
            
            # Make prediction
            predictions = self.model.predict(img_array, verbose=0)
            
            # Decode predictions to human-readable labels
            decoded_predictions = decode_predictions(predictions, top=top_k)[0]
            
            return decoded_predictions
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            return None
    
    def display_predictions(self, image_path, top_k=5):
        """Display predictions in a clear, formatted way."""
        print(f"\n{'='*60}")
        print(f"Image Recognition Results for: {os.path.basename(image_path)}")
        print(f"{'='*60}\n")
        
        predictions = self.predict(image_path, top_k)
        
        if predictions is None:
            print("Failed to get predictions.")
            return
        
        print(f"Top {top_k} Predictions:")
        print(f"{'-'*60}")
        
        for i, (class_id, class_name, confidence) in enumerate(predictions, 1):
            confidence_percent = confidence * 100
            print(f"{i}. {class_name}")
            print(f"   Class ID: {class_id}")
            print(f"   Confidence: {confidence_percent:.2f}%")
            print(f"{'-'*60}")
        
        # Highlight the top prediction
        top_prediction = predictions[0]
        print(f"\n🎯 Most Likely: {top_prediction[1]} ({top_prediction[2]*100:.2f}% confidence)")


def main():
    """Main function to run the image recognition."""
    # Initialize the recognizer
    recognizer = ImageRecognizer()
    
    # Get image path from user
    print("\n" + "="*60)
    print("Image Recognition using MobileNetV2 (pre-trained on ImageNet)")
    print("="*60)
    
    image_path = input("\nEnter the path to your image file: ").strip()
    
    # Remove quotes if user added them
    image_path = image_path.strip('"').strip("'")
    
    # If user just pressed enter, use a default sample image
    if not image_path:
        image_path = "sample_image.jpg"
        print(f"No path provided. Looking for: {image_path}")
    
    # Perform recognition
    recognizer.display_predictions(image_path)


if __name__ == "__main__":
    main()
