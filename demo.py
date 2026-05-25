import torch
from PIL import Image
from RealESRGAN import RealESRGAN

def ai_enhance_image(input_path, output_path):
    try:
        # Detect if a GPU is available, otherwise use CPU
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        
        # Load the AI model (scales up by 4x while restoring details)
        print("Loading AI Super-Resolution Model...")
        model = RealESRGAN(device, scale=4)
        model.load_weights('weights/RealESRGAN_x4plus.pth', download=True)
        
        # Open your blurred image
        print("Processing image and reconstructing textures. Please wait...")
        image = Image.open(input_path).convert('RGB')
        
        # Run the AI upscaler
        sr_image = model.predict(image)
        
        # Optional: Resize it back down slightly if 4x scale makes the file too large
        # sr_image = sr_image.resize(image.size, Image.Resampling.LANCZOS)
        
        # Save the crisp result
        sr_image.save(output_path)
        print(f"Success! Clear AI-enhanced image saved as: {output_path}")
        
    except Exception as e:
        print(f"An error occurred during AI processing: {e}")

if __name__ == "__main__":
    # Point this to your original blurred photo (the one BEFORE the noisy grid look)
    ai_enhance_image("demo.jpeg", "bag_ai_restored.jpg")