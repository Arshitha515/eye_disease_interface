from flask import Flask, render_template, request, url_for
from werkzeug.utils import secure_filename
import os
import pathlib
import torch
from fastai.vision.all import *
from predict_and_explain import predict_and_explain
from random import random

# ✅ Patch PosixPath for Windows compatibility with FastAI
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

# ✅ Flask app setup
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
OUTPUT_FOLDER = 'static/outputs'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ✅ Ensure required folders exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ✅ Load FastAI model
model_path = Path("models/retinal_model_blurred.pkl")
learn = load_learner(model_path)

# ✅ Rebuild DataLoaders for SHAP (required)
dls = ImageDataLoaders.from_folder(
    path='dataset/blurred_dataset',
    train='.',
    valid_pct=0.2,
    item_tfms=Resize(224),
    batch_tfms=aug_transforms(),
    bs=8,
    device=torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
)
learn.dls = dls

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return "No file uploaded", 400
    
    file = request.files['file']
    if file.filename == '':
        return "No selected file", 400
    
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    # Create a unique folder name for this analysis
    output_folder = filename.split('.')[0]
    
    try:
        result = predict_and_explain(filepath, learn, output_folder=output_folder)
        
        # Debug: Check if files were created successfully
        for path in [result['gradcam_path'], result['shap_path']]:
            full_path = os.path.join('static', path)
            if os.path.exists(full_path):
                print(f"✅ File exists: {full_path}")
            else:
                print(f"❌ File not found: {full_path}")
        
        # Convert confidence to percentage for display
        confidence_pct = float(result['confidence']) * 100
        
        return render_template('result.html',
                               prediction=result['prediction'],
                               confidence=f"{confidence_pct:.2f}",
                               gradcam_path=result['gradcam_path'],
                               shap_path=result['shap_path'])
    
    except Exception as e:
        import traceback
        print(f"❌ Error during prediction: {str(e)}")
        traceback.print_exc()
        return f"❌ Error during prediction: {str(e)}", 500

if __name__ == "__main__":
    print("🚀 Starting Flask on http://127.0.0.1:5000")
    print("🧠 CUDA Available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("🎯 Using GPU:", torch.cuda.get_device_name(0))
    else:
        print("🖥 Falling back to CPU")
    app.run(debug=True)