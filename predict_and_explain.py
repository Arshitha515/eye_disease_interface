from fastai.vision.all import load_learner, PILImage, ImageDataLoaders, Resize, aug_transforms
from pathlib import Path
import torch
import numpy as np
import os
import matplotlib.pyplot as plt
import cv2
import uuid
import glob
import shap
import pathlib

# Make sure Windows handles paths properly
if os.name == 'nt':
    pathlib.PosixPath = pathlib.WindowsPath

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def apply_gradcam(image_path, learn, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    img = PILImage.create(image_path)
    dl = learn.dls.test_dl([img])
    inp = dl.one_batch()[0].to(device)
    model = learn.model.eval().to(device)

    target_layer = None
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            target_layer = module

    activations = []
    gradients = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    f_hook = target_layer.register_forward_hook(forward_hook)
    b_hook = target_layer.register_full_backward_hook(backward_hook)

    output = model(inp)
    pred_class = output.argmax().item()

    model.zero_grad()
    output[0, pred_class].backward()

    f_hook.remove()
    b_hook.remove()

    act = activations[0].squeeze().detach().cpu().numpy()
    grad = gradients[0].squeeze().detach().cpu().numpy()
    weights = np.mean(grad, axis=(1, 2))
    cam = np.sum(weights[:, None, None] * act, axis=0)

    cam = np.maximum(cam, 0)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = cv2.resize(cam, (img.size[0], img.size[1]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)

    img_np = np.array(img)
    if len(img_np.shape) == 2:
        img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
    elif img_np.shape[2] == 4:
        img_np = img_np[:, :, :3]

    heatmap = cv2.resize(heatmap, (img_np.shape[1], img_np.shape[0]))
    overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)

    gradcam_filename = f"gradcam_{uuid.uuid4().hex[:8]}.jpg"
    gradcam_path = os.path.join(save_dir, gradcam_filename)
    cv2.imwrite(gradcam_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    print(f"✅ GradCAM saved to: {gradcam_path}")
    return gradcam_filename


def explain_with_shap(image_path, learn, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    model = learn.model.eval().to(device)

    def replace_relu(module):
        for name, child in module.named_children():
            if isinstance(child, torch.nn.ReLU) and child.inplace:
                setattr(module, name, torch.nn.ReLU(inplace=False))
            else:
                replace_relu(child)

    replace_relu(model)

    # ✅ Rebuild DataLoaders if not present
    if learn.dls is None or len(learn.dls.train_ds) == 0:
        print("🔁 Rebuilding DataLoaders for SHAP support...")
        dls = ImageDataLoaders.from_folder(
            path='dataset/blurred_dataset',
            train='.',
            valid_pct=0.2,
            item_tfms=Resize(224),
            batch_tfms=aug_transforms(),
            bs=8,
            device=device
        )
        learn.dls = dls
        print("✅ Rebuilt DataLoaders.")
    else:
        print("✅ DataLoaders present.")

    try:
        background = learn.dls.train.one_batch()[0][:5].to(device)
    except Exception as e:
        print(f"⚠️ Using random background due to: {str(e)}")
        background = torch.randn((5, 3, 224, 224), device=device)

    explainer = shap.GradientExplainer(model, background)

    img = PILImage.create(image_path)
    test_dl = learn.dls.test_dl([img])
    test_img = test_dl.one_batch()[0].to(device).requires_grad_(True)

    with torch.no_grad():
        preds = model(test_img)
        pred_class = preds.argmax(dim=1)[0].item()

    try:
        shap_values = explainer.shap_values(test_img)
    except Exception as e:
        print(f"❌ Error getting SHAP values: {str(e)}")
        shap_values = None

    input_img = test_img.squeeze().cpu().permute(1, 2, 0).detach().numpy()
    input_img = np.clip(input_img, 0, 1)

    shap_filename = f"shap_{uuid.uuid4().hex[:8]}.jpg"
    shap_path = os.path.join(save_dir, shap_filename)

    plt.figure(figsize=(16, 8))
    plt.subplot(1, 2, 1)
    plt.title("Original Image")
    plt.imshow(input_img)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("SHAP Feature Importance")

    try:
        if shap_values is not None and isinstance(shap_values, np.ndarray):
            if shap_values.ndim == 5:
                shap_data = shap_values[0]
                shap_aggregated = np.mean(np.abs(shap_data[:3, :, :, :]), axis=3)
                importance = np.sum(shap_aggregated, axis=0)
            elif shap_values.ndim == 4:
                shap_data = shap_values[0] if shap_values.shape[0] == 1 else shap_values
                importance = np.sum(np.abs(shap_data), axis=0)
            elif shap_values.ndim == 3:
                importance = np.sum(np.abs(shap_values), axis=0)
            else:
                raise ValueError("Unexpected SHAP value shape.")

            importance = importance / (importance.max() + 1e-8)
            plt.imshow(np.mean(input_img, axis=2), cmap='gray', alpha=0.7)
            plt.imshow(importance, cmap='hot', alpha=0.6)
            plt.colorbar(label='SHAP Importance')
        else:
            plt.imshow(np.mean(input_img, axis=2), cmap='gray')
            plt.text(0.5, 0.5, "Unable to compute SHAP values", ha='center', va='center', transform=plt.gca().transAxes)
    except Exception as e:
        print(f"❌ Error during SHAP visualization: {str(e)}")
        plt.imshow(np.mean(input_img, axis=2), cmap='gray')
        plt.text(0.5, 0.5, f"Error:\n{str(e)}", ha='center', va='center', transform=plt.gca().transAxes)

    plt.axis("off")
    plt.tight_layout()
    plt.savefig(shap_path, bbox_inches='tight', dpi=150)
    plt.close()

    print(f"✅ SHAP image saved to: {shap_path}")
    return shap_filename


def predict_and_explain(image_path, learn=None, output_folder=""):
    output_dir = os.path.join("static", "outputs", output_folder)
    os.makedirs(output_dir, exist_ok=True)
    for f in glob.glob(os.path.join(output_dir, "*")):
        os.remove(f)

    model_path = Path("models/retinal_model_blurred.pkl")
    learn = load_learner(model_path)

    img = PILImage.create(image_path)
    pred_class, pred_idx, probs = learn.predict(img)
    conf = float(probs[pred_idx])

    print(f"\n🧠 Predicted Disease: {pred_class}")
    print(f"🔍 Confidence: {conf:.4f}")

    grad_filename = apply_gradcam(image_path, learn, output_dir)
    shap_filename = explain_with_shap(image_path, learn, output_dir)

    return {
        "prediction": str(pred_class),
        "confidence": f"{conf:.4f}",
        "gradcam_path": f"outputs/{output_folder}/{grad_filename}",
        "shap_path": f"outputs/{output_folder}/{shap_filename}"
    }
