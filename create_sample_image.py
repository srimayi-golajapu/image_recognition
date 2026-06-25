from PIL import Image, ImageDraw, ImageFont
import numpy as np


def create_sample_image():
    """Create a simple sample image for testing the recognition model."""
    # Create a new image (224x224 RGB)
    img = Image.new('RGB', (224, 224), color='lightblue')
    draw = ImageDraw.Draw(img)
    
    # Draw a simple shape (a red circle in the center)
    center_x, center_y = 112, 112
    radius = 80
    draw.ellipse([center_x - radius, center_y - radius, 
                  center_x + radius, center_y + radius], 
                 fill='red', outline='darkred', width=3)
    
    # Add some text
    try:
        # Try to use a default font
        font = ImageFont.truetype("arial.ttf", 30)
    except:
        # Fall back to default font if arial is not available
        font = ImageFont.load_default()
    
    draw.text((50, 180), "Sample Image", fill='black', font=font)
    
    # Save the image
    img.save('sample_image.jpg')
    print("Sample image created: sample_image.jpg")


if __name__ == "__main__":
    create_sample_image()
