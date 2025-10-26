from flask import Flask, render_template, request, jsonify
from PIL import Image
import os
import io
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

print("Loading image-captioning model...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")

model.eval()
if torch.cuda.is_available():
    model.to('cuda')

@app.route('/')
def index():
    return render_template('index.html')
@app.route('/api/caption', methods=['POST'])
def caption():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    try:
        # Read the uploaded image
        image = Image.open(file.stream).convert('RGB')

        # Debug print: confirm image loaded
        print("Image uploaded:", file.filename)
        print("Image size:", image.size)

        # Process image for BLIP
        inputs = processor(images=image, return_tensors='pt')
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        # Generate caption
        with torch.no_grad():
            output = model.generate(**inputs, max_length=50, num_beams=5)
        caption = processor.decode(output[0], skip_special_tokens=True)

        print("Generated caption:", caption)
        return jsonify({'caption': caption})

    except Exception as e:
        print("Error:", e)
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
