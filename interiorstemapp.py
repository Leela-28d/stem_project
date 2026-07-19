from flask import Flask, render_template, request, jsonify, redirect, url_for
import os
from diffusers import StableDiffusionPipeline
from PIL import Image
from datetime import datetime
import torch
import nest_asyncio
from pyngrok import ngrok

nest_asyncio.apply()
current_dir = os.getcwd()

template_dir = os.path.join(current_dir, 'template')
app = Flask(__name__, template_folder=template_dir)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
print("Stable Diffusion pipeline loaded.")

if not os.path.exists('static'):
    os.makedirs('static')
    print("Created 'static' directory.")

@app.route('/')
def home():
    return render_template('frontlook.html')

@app.route('/speakpage.html')
def speakpage():
    return render_template('speakpage.html')

@app.route('/result')
def result_page():
    image_url = request.args.get('image_url')
    if not image_url:
        return redirect(url_for('home'))
    return render_template('result.html', image_url=image_url)

@app.route('/generate', methods=['POST'])
def generate():
    try:
        text_input = request.form.get('text_input')
        if not text_input:
            return jsonify({'status': 'error', 'message': 'No text input provided'}), 400

        prompt = text_input
        print(f"Generating image for prompt: '{prompt}'")
        image = pipe(prompt).images[0]
        print("Image generated.")
        filename = f"generated_{datetime.now().strftime('%Y%m%d%H%M%S')}.png"
        image_path = os.path.join('static', filename)
        image.save(image_path)
        print(f"Image saved to {image_path}")
        return jsonify({'status': 'success', 'image_url': f'/static/{filename}'})

    except Exception as e:
        print(f"Error during image generation: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

if __name__ == '__main__':
    print("Starting ngrok tunnel...")
    ngrok.set_auth_token("2xkx4sX1eszevKCekKv156Vqj9R_5RZ4wx4JxqKuWeYEjN7or")
    public_url = ngrok.connect(5000, bind_tls=True)
    print(f"Flask app running on: {public_url}")
    app.run()