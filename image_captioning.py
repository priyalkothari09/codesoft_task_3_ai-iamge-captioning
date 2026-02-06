from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch

print("=" * 40)
print(" 🖼️ Image Captioning AI 🤖 ")
print("=" * 40)

# Load model & processor
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# Take image input
image_path = input("Enter image path (e.g., sample_image.jpg): ")

try:
    image = Image.open(image_path).convert("RGB")

    # Preprocess image
    inputs = processor(image, return_tensors="pt")

    # Generate caption
    with torch.no_grad():
        output = model.generate(**inputs)

    caption = processor.decode(output[0], skip_special_tokens=True)

    print("\n📝 Generated Caption:")
    print(f"👉 {caption}")

except Exception as e:
    print("\n❌ Error:", e)
    print("Please check the image path and try again.")
