



from fastai.vision.all import load_learner, PILImage
from pathlib import Path
import torch
import pathlib
import os  # ✅ This line was missing

# ✅ Make sure Windows handles paths properly
if os.name == 'nt':
    pathlib.PosixPath = pathlib.WindowsPath

# ✅ Load the trained model
model_path = Path("models/retinal_model_blurred.pkl")
learn = load_learner(model_path)

# ✅ Print class vocabulary to verify labels
print("📂 Class Vocab:", learn.dls.vocab)

# ✅ Path to the test image you want to predict
test_img_path = Path("static/uploads/_1_4540560.jpg")  # Change this to any image path you want

# ✅ Run prediction
img = PILImage.create(test_img_path)
pred_class, pred_idx, probs = learn.predict(img)

# ✅ Print result
print(f"\n🧠 Predicted Disease: {pred_class}")
print(f"🔍 Confidence: {probs[pred_idx]:.4f}")
