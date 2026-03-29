# import os
# import json
# import streamlit as st
# from PIL import Image
# import numpy as np
# import cv2
# import matplotlib.pyplot as plt
# import ollama

# st.set_page_config(page_title="Chest X-ray — Binary -> 14-class Pipeline", layout="centered")

# os.environ["OLLAMA_NO_CUDA"] = "1"

# # ----------------- CONFIG -----------------
# BINARY_MODEL_PATH_STATE = "best_model.pth"
# MULTI_MODEL_PATH = "basemodel.h5"
# LABELS_PATH = "labels.json"
# IMG_SIZE = 224

# DEVICE = "cpu"

# # ----------------- UI -----------------
# st.title("Chest X-ray — Binary → 14-class Pipeline")

# uploaded = st.file_uploader("Upload image", type=["png","jpg","jpeg"])
# run_btn = st.button("Run pipeline")
# show_gradcam = st.button("Show Grad-CAM")

# # ----------------- Labels -----------------
# DEFAULT_LABELS = [
# "Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
# "Emphysema","Fibrosis","Hernia","Infiltration","Mass",
# "Nodule","Pleural_Thickening","Pneumonia","Pneumothorax"
# ]

# def load_labels(path):
#     if os.path.exists(path):
#         try:
#             with open(path) as f:
#                 return json.load(f)
#         except:
#             return DEFAULT_LABELS
#     return DEFAULT_LABELS

# LABELS = load_labels(LABELS_PATH)
# selected_disease = None

# if uploaded:
#     selected_disease = st.selectbox("Select disease to visualize", LABELS)

# # ----------------- LLM -----------------
# def get_llm_medical_advice(disease_list):
#     prompt = f"""
# Chest X-ray AI detected:
# {", ".join(disease_list)}

# Explain disease, treatment, precautions.
# """
#     response = ollama.chat(
#         model="llama3",
#         messages=[{"role":"user","content":prompt}]
#     )
#     return response["message"]["content"]

# # ----------------- Imports -----------------
# import torch
# from torchvision import transforms, models
# import torch.nn as nn
# import tensorflow as tf

# # ----------------- Preprocess -----------------
# def preprocess_pil_for_keras(pil_img):
#     img = pil_img.resize((IMG_SIZE, IMG_SIZE)).convert("RGB")
#     arr = np.array(img).astype("float32") / 255.0
#     return np.expand_dims(arr, 0)

# val_tfms = transforms.Compose([
#     transforms.Resize((IMG_SIZE, IMG_SIZE)),
#     transforms.ToTensor(),
#     transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
# ])

# # ----------------- Models -----------------
# @st.cache_resource
# def load_keras_model(path):
#     return tf.keras.models.load_model(path, compile=False)

# @st.cache_resource
# def load_binary_pytorch(path):
#     model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
#     in_features = model.classifier[1].in_features
#     model.classifier[1] = nn.Linear(in_features,2)

#     state = torch.load(path,map_location="cpu")
#     model.load_state_dict(state, strict=False)
#     model.eval()
#     return model

# # ----------------- Inference -----------------
# def run_keras(model, pil):
#     x = preprocess_pil_for_keras(pil)
#     preds = model.predict(x)
#     preds = np.array(preds).squeeze()
#     return preds

# def run_binary(model, pil):
#     x = val_tfms(pil).unsqueeze(0)
#     with torch.no_grad():
#         logits = model(x)
#     logits = logits.numpy()[0]
#     ex = np.exp(logits - np.max(logits))
#     probs = ex / ex.sum()
#     return probs[0], probs[1]

# # ----------------- Grad-CAM -----------------
# def grad_cam(model, pil, class_idx=1):

#     features = model.features

#     fmap = None
#     grad = None

#     def f_hook(m,i,o):
#         nonlocal fmap
#         fmap = o

#     def b_hook(m,gi,go):
#         nonlocal grad
#         grad = go[0]

#     h1 = features.register_forward_hook(f_hook)
#     h2 = features.register_full_backward_hook(b_hook)

#     x = val_tfms(pil).unsqueeze(0)

#     logits = model(x)
#     score = logits[0, class_idx]

#     model.zero_grad()
#     score.backward()

#     weights = grad.mean(dim=(2,3), keepdim=True)
#     cam = (weights * fmap).sum(dim=1).squeeze().detach().numpy()

#     cam = np.maximum(cam, 0)
#     cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
#     cam = (cam - cam.min())/(cam.max()-cam.min()+1e-8)

#     h1.remove()
#     h2.remove()

#     return cam

# # ----------------- PIPELINE -----------------
# if run_btn and uploaded:

#     pil = Image.open(uploaded).convert("RGB")
#     st.image(pil,width=300)

#     binary_model = load_binary_pytorch(BINARY_MODEL_PATH_STATE)

#     nof, dis = run_binary(binary_model, pil)

#     st.write("No Finding:",nof)
#     st.write("Disease:",dis)

#     if dis > 0.5:

#         keras_model = load_keras_model(MULTI_MODEL_PATH)
#         preds = run_keras(keras_model, pil)

#         st.subheader("14-class predictions")

#         idxs = np.argsort(-preds)

#         for i in idxs[:14]:
#             st.write(LABELS[i], preds[i])

#         # LLM
#         top = [LABELS[i] for i in idxs[:3] if preds[i] > 0.2]

#         if top:
#             st.subheader("AI Explanation")
#             st.write(get_llm_medical_advice(top))

# # ----------------- SEPARATE GRAD-CAM -----------------
# if show_gradcam:

#     if uploaded is None:
#         st.warning("Upload image first")
#     else:
#         pil = Image.open(uploaded).convert("RGB")

#         binary_model = load_binary_pytorch(BINARY_MODEL_PATH_STATE)

#         cam = grad_cam(binary_model, pil, class_idx=1)

#         img_np = np.array(pil.resize((IMG_SIZE, IMG_SIZE)))

#         heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
#         heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

#         overlay = (0.5 * img_np + 0.5 * heatmap).astype(np.uint8)

#         st.subheader("Grad-CAM Heatmap")
#         st.image(overlay, width=300)
# import os
# import json
# import streamlit as st
# from PIL import Image
# import numpy as np
# import cv2
# import matplotlib.pyplot as plt
# import ollama

# st.set_page_config(page_title="Chest X-ray — Binary -> 14-class Pipeline", layout="centered")

# os.environ["OLLAMA_NO_CUDA"] = "1"

# # ----------------- CONFIG -----------------
# BINARY_MODEL_PATH_STATE = "best_model.pth"
# MULTI_MODEL_PATH = "basemodel.h5"
# LABELS_PATH = "labels.json"
# IMG_SIZE = 224

# DEVICE = "cpu"

# # ----------------- UI -----------------
# st.title("Chest X-ray — Binary → 14-class Pipeline")

# uploaded = st.file_uploader("Upload image", type=["png","jpg","jpeg"])
# run_btn = st.button("Run pipeline")
# show_gradcam = st.button("Show Grad-CAM")
# download_csv_btn = st.button("Download predictions CSV")
# clear_state_btn = st.button("Clear session state")

# # ----------------- Labels -----------------
# DEFAULT_LABELS = [
# "Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
# "Emphysema","Fibrosis","Hernia","Infiltration","Mass",
# "Nodule","Pleural_Thickening","Pneumonia","Pneumothorax"
# ]

# def load_labels(path):
#     if os.path.exists(path):
#         try:
#             with open(path) as f:
#                 return json.load(f)
#         except:
#             return DEFAULT_LABELS
#     return DEFAULT_LABELS

# LABELS = load_labels(LABELS_PATH)

# # ----------------- LLM -----------------
# def get_llm_medical_advice(disease_list):
#     prompt = f"""
# Chest X-ray AI detected:
# {", ".join(disease_list)}

# Explain disease, treatment, precautions.
# """
#     response = ollama.chat(
#         model="tinyllama",
#         messages=[{"role":"user","content":prompt}]
#     )
#     return response["message"]["content"]

# # ----------------- Imports -----------------
# import torch
# from torchvision import transforms, models
# import torch.nn as nn
# import tensorflow as tf

# # ----------------- Preprocess -----------------
# def preprocess_pil_for_keras(pil_img):
#     img = pil_img.resize((IMG_SIZE, IMG_SIZE)).convert("RGB")
#     arr = np.array(img).astype("float32") / 255.0
#     return np.expand_dims(arr, 0)

# val_tfms = transforms.Compose([
#     transforms.Resize((IMG_SIZE, IMG_SIZE)),
#     transforms.ToTensor(),
#     transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
# ])

# # ----------------- Models -----------------
# @st.cache_resource
# def load_keras_model(path):
#     return tf.keras.models.load_model(path, compile=False)

# @st.cache_resource
# def load_binary_pytorch(path):
#     model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
#     in_features = model.classifier[1].in_features
#     model.classifier[1] = nn.Linear(in_features,2)

#     state = torch.load(path,map_location="cpu")
#     model.load_state_dict(state, strict=False)
#     model.eval()
#     return model

# # ----------------- Inference -----------------
# def run_keras(model, pil):
#     x = preprocess_pil_for_keras(pil)
#     preds = model.predict(x)
#     preds = np.array(preds).squeeze()
#     return preds

# def run_binary(model, pil):
#     x = val_tfms(pil).unsqueeze(0)
#     with torch.no_grad():
#         logits = model(x)
#     logits = logits.numpy()[0]
#     ex = np.exp(logits - np.max(logits))
#     probs = ex / ex.sum()
#     return probs[0], probs[1]

# # ----------------- Grad-CAM -----------------
# def grad_cam(model, pil, class_idx=1):

#     features = model.features

#     fmap = None
#     grad = None

#     def f_hook(m,i,o):
#         nonlocal fmap
#         fmap = o

#     def b_hook(m,gi,go):
#         nonlocal grad
#         grad = go[0]

#     h1 = features.register_forward_hook(f_hook)
#     h2 = features.register_full_backward_hook(b_hook)

#     x = val_tfms(pil).unsqueeze(0)

#     logits = model(x)
#     score = logits[0, class_idx]

#     model.zero_grad()
#     score.backward()

#     weights = grad.mean(dim=(2,3), keepdim=True)
#     cam = (weights * fmap).sum(dim=1).squeeze().detach().numpy()

#     cam = np.maximum(cam, 0)
#     cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
#     cam = (cam - cam.min())/(cam.max()-cam.min()+1e-8)

#     h1.remove()
#     h2.remove()

#     return cam

# # ----------------- PIPELINE -----------------
# if run_btn and uploaded:

#     pil = Image.open(uploaded).convert("RGB")
#     st.image(pil,width=300)

#     binary_model = load_binary_pytorch(BINARY_MODEL_PATH_STATE)

#     nof, dis = run_binary(binary_model, pil)

#     st.write("No Finding:",nof)
#     st.write("Disease:",dis)

#     if dis > 0.5:

#         keras_model = load_keras_model(MULTI_MODEL_PATH)
#         preds = run_keras(keras_model, pil)

#         st.subheader("14-class predictions")

#         idxs = np.argsort(-preds)

#         for i in idxs[:14]:
#             st.write(LABELS[i], preds[i])

#         # LLM
#         top = [LABELS[i] for i in idxs[:3] if preds[i] > 0.2]

#         if top:
#             st.subheader("AI Explanation")
#             st.write(get_llm_medical_advice(top))

# # ----------------- SEPARATE GRAD-CAM -----------------
# if show_gradcam:

#     if uploaded is None:
#         st.warning("Upload image first")
#     else:
#         pil = Image.open(uploaded).convert("RGB")

#         binary_model = load_binary_pytorch(BINARY_MODEL_PATH_STATE)

#         cam = grad_cam(binary_model, pil, class_idx=1)

#         img_np = np.array(pil.resize((IMG_SIZE, IMG_SIZE)))

#         heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
#         heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

#         overlay = (0.5 * img_np + 0.5 * heatmap).astype(np.uint8)

#         st.subheader("Grad-CAM Heatmap")
#         st.image(overlay, width=300)

# if download_csv_btn:

#     if "nof" not in st.session_state:
#         st.warning("Run pipeline first")
#     else:
#         rows = []

#         rows.append({"Label":"No Finding", "Prob":st.session_state["nof"]})
#         rows.append({"Label":"Disease", "Prob":st.session_state["dis"]})

#         if "preds" in st.session_state:
#             for i in range(len(st.session_state["preds"])):
#                 rows.append({
#                     "Label": LABELS[i],
#                     "Prob": float(st.session_state["preds"][i])
#                 })

#         import pandas as pd
#         df = pd.DataFrame(rows)

#         csv = df.to_csv(index=False).encode("utf-8")

#         st.download_button("Download CSV file", csv, "predictions.csv")
# if clear_state_btn:
#     st.session_state.clear()
#     st.success("Cleared")



# import os
# import json
# import streamlit as st
# from PIL import Image
# import numpy as np
# import cv2
# import matplotlib.pyplot as plt
# import ollama

# st.set_page_config(page_title="Chest X-ray — Binary -> 14-class Pipeline", layout="centered")

# os.environ["OLLAMA_NO_CUDA"] = "1"

# # ----------------- CONFIG -----------------
# BINARY_MODEL_PATH_STATE = "best_model.pth"
# MULTI_MODEL_PATH = "basemodel.h5"
# LABELS_PATH = "labels.json"
# IMG_SIZE = 224

# DEVICE = "cpu"

# # ----------------- UI -----------------
# st.title("Chest X-ray — Binary → 14-class Pipeline")

# uploaded = st.file_uploader("Upload image", type=["png","jpg","jpeg"])
# run_btn = st.button("Run pipeline")
# show_gradcam = st.button("Show Grad-CAM")
# download_csv_btn = st.button("Download predictions CSV")
# clear_state_btn = st.button("Clear session state")

# # ----------------- Lifestyle Survey (NEW) -----------------
# with st.sidebar:
#     st.header("Lifestyle Survey")

#     smoker = st.selectbox("Smoker?", ["No", "Yes"])
#     cigarettes = 0

#     if smoker == "Yes":
#         cigarettes = st.number_input("Cigarettes per day", 0, 50)

#     drinker = st.selectbox("Drinker?", ["No", "Yes"])
#     drinks = 0

#     if drinker == "Yes":
#         drinks = st.number_input("Drinks per month", 0, 100)

#     st.subheader("Status")
#     st.write(f"Smoker: {smoker}")
#     st.write(f"Drinker: {drinker}")

# # ----------------- Labels -----------------
# DEFAULT_LABELS = [
# "Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
# "Emphysema","Fibrosis","Hernia","Infiltration","Mass",
# "Nodule","Pleural_Thickening","Pneumonia","Pneumothorax"
# ]

# def load_labels(path):
#     if os.path.exists(path):
#         try:
#             with open(path) as f:
#                 return json.load(f)
#         except:
#             return DEFAULT_LABELS
#     return DEFAULT_LABELS

# LABELS = load_labels(LABELS_PATH)

# # ----------------- LLM (MODIFIED ONLY) -----------------
# def get_llm_medical_advice(disease_list):

#     prompt = f"""
# Chest X-ray AI detected:
# {", ".join(disease_list)}

# Patient lifestyle:
# - Smoker: {smoker}
# - Cigarettes per day: {cigarettes}
# - Drinker: {drinker}
# - Drinks per month: {drinks}

# Explain disease, risks, and give medical advice based on lifestyle.
# """

#     response = ollama.chat(
#         model="tinyllama",
#         messages=[{"role":"user","content":prompt}]
#     )

#     return response["message"]["content"]

# # ----------------- Imports -----------------
# import torch
# from torchvision import transforms, models
# import torch.nn as nn
# import tensorflow as tf

# # ----------------- Preprocess -----------------
# def preprocess_pil_for_keras(pil_img):
#     img = pil_img.resize((IMG_SIZE, IMG_SIZE)).convert("RGB")
#     arr = np.array(img).astype("float32") / 255.0
#     return np.expand_dims(arr, 0)

# val_tfms = transforms.Compose([
#     transforms.Resize((IMG_SIZE, IMG_SIZE)),
#     transforms.ToTensor(),
#     transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
# ])

# # ----------------- Models -----------------
# @st.cache_resource
# def load_keras_model(path):
#     return tf.keras.models.load_model(path, compile=False)

# @st.cache_resource
# def load_binary_pytorch(path):
#     model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
#     in_features = model.classifier[1].in_features
#     model.classifier[1] = nn.Linear(in_features,2)

#     state = torch.load(path,map_location="cpu")
#     model.load_state_dict(state, strict=False)
#     model.eval()
#     return model

# # ----------------- Inference -----------------
# def run_keras(model, pil):
#     x = preprocess_pil_for_keras(pil)
#     preds = model.predict(x)
#     preds = np.array(preds).squeeze()
#     return preds

# def run_binary(model, pil):
#     x = val_tfms(pil).unsqueeze(0)
#     with torch.no_grad():
#         logits = model(x)
#     logits = logits.numpy()[0]
#     ex = np.exp(logits - np.max(logits))
#     probs = ex / ex.sum()
#     return probs[0], probs[1]

# # ----------------- Grad-CAM -----------------
# def grad_cam(model, pil, class_idx=1):

#     features = model.features

#     fmap = None
#     grad = None

#     def f_hook(m,i,o):
#         nonlocal fmap
#         fmap = o

#     def b_hook(m,gi,go):
#         nonlocal grad
#         grad = go[0]

#     h1 = features.register_forward_hook(f_hook)
#     h2 = features.register_full_backward_hook(b_hook)

#     x = val_tfms(pil).unsqueeze(0)

#     logits = model(x)
#     score = logits[0, class_idx]

#     model.zero_grad()
#     score.backward()

#     weights = grad.mean(dim=(2,3), keepdim=True)
#     cam = (weights * fmap).sum(dim=1).squeeze().detach().numpy()

#     cam = np.maximum(cam, 0)
#     cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
#     cam = (cam - cam.min())/(cam.max()-cam.min()+1e-8)

#     h1.remove()
#     h2.remove()

#     return cam

# # ----------------- PIPELINE -----------------
# if run_btn and uploaded:

#     pil = Image.open(uploaded).convert("RGB")
#     st.image(pil,width=300)

#     binary_model = load_binary_pytorch(BINARY_MODEL_PATH_STATE)

#     nof, dis = run_binary(binary_model, pil)

#     st.session_state["nof"] = nof
#     st.session_state["dis"] = dis

#     st.write("No Finding:",nof)
#     st.write("Disease:",dis)

#     if dis > 0.5:

#         keras_model = load_keras_model(MULTI_MODEL_PATH)
#         preds = run_keras(keras_model, pil)

#         st.session_state["preds"] = preds

#         st.subheader("14-class predictions")

#         idxs = np.argsort(-preds)

#         for i in idxs[:14]:
#             st.write(LABELS[i], preds[i])

#         top = [LABELS[i] for i in idxs[:3] if preds[i] > 0.2]

#         if top:
#             st.subheader("AI Explanation")
#             st.write(get_llm_medical_advice(top))

# # ----------------- SEPARATE GRAD-CAM -----------------
# if show_gradcam:

#     if uploaded is None:
#         st.warning("Upload image first")
#     else:
#         pil = Image.open(uploaded).convert("RGB")

#         binary_model = load_binary_pytorch(BINARY_MODEL_PATH_STATE)

#         cam = grad_cam(binary_model, pil, class_idx=1)

#         img_np = np.array(pil.resize((IMG_SIZE, IMG_SIZE)))

#         heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
#         heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

#         overlay = (0.5 * img_np + 0.5 * heatmap).astype(np.uint8)

#         st.subheader("Grad-CAM Heatmap")
#         st.image(overlay, width=300)

# # ----------------- CSV DOWNLOAD -----------------
# if download_csv_btn:

#     if "nof" not in st.session_state:
#         st.warning("Run pipeline first")
#     else:
#         rows = []

#         rows.append({"Label":"No Finding", "Prob":st.session_state["nof"]})
#         rows.append({"Label":"Disease", "Prob":st.session_state["dis"]})

#         if "preds" in st.session_state:
#             for i in range(len(st.session_state["preds"])):
#                 rows.append({
#                     "Label": LABELS[i],
#                     "Prob": float(st.session_state["preds"][i])
#                 })

#         import pandas as pd
#         df = pd.DataFrame(rows)

#         csv = df.to_csv(index=False).encode("utf-8")

#         st.download_button("Download CSV file", csv, "predictions.csv")

# # ----------------- CLEAR -----------------
# if clear_state_btn:
#     st.session_state.clear()
#     st.success("Cleared")

import os
import json
import streamlit as st
from PIL import Image
import numpy as np
import cv2
import ollama

st.set_page_config(
    page_title="PulmoScan — AI Chest Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🫁"
)

os.environ["OLLAMA_NO_CUDA"] = "1"

# ══════════════════════════════════════════════════════════════════════
#  DESIGN SYSTEM
# ══════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');

/* ══ TOKENS ══════════════════════════════════════════════════════════ */
:root {
  /* Background layers */
  --bg-base:     #04080f;
  --bg-deep:     #070d18;
  --bg-mid:      #0b1322;

  /* Glass surfaces */
  --glass-bg:    rgba(255,255,255,0.028);
  --glass-bg2:   rgba(255,255,255,0.048);
  --glass-border: rgba(255,255,255,0.07);
  --glass-glow:  rgba(255,255,255,0.03);

  /* Gradients */
  --grad-teal:   linear-gradient(135deg, #0ef0d4 0%, #0dbdff 100%);
  --grad-rose:   linear-gradient(135deg, #ff6b6b 0%, #ff9a56 100%);
  --grad-violet: linear-gradient(135deg, #a78bfa 0%, #7c3aed 100%);
  --grad-sage:   linear-gradient(135deg, #34d399 0%, #059669 100%);
  --grad-amber:  linear-gradient(135deg, #fbbf24 0%, #f97316 100%);
  --grad-hero:   linear-gradient(135deg, #0ef0d4 0%, #0dbdff 50%, #a78bfa 100%);

  /* Text */
  --text-primary:   rgba(255,255,255,0.92);
  --text-secondary: rgba(255,255,255,0.52);
  --text-tertiary:  rgba(255,255,255,0.28);

  /* Shadows */
  --shadow-sm:  0 2px 8px rgba(0,0,0,0.4);
  --shadow-md:  0 8px 32px rgba(0,0,0,0.5);
  --shadow-lg:  0 20px 60px rgba(0,0,0,0.6);
  --shadow-teal: 0 0 30px rgba(14,240,212,0.12);

  /* Typography */
  --font-sans: 'Outfit', sans-serif;
  --font-mono: 'JetBrains Mono', monospace;

  /* Spacing rhythm */
  --r-xs: 6px;
  --r-sm: 10px;
  --r-md: 16px;
  --r-lg: 24px;
  --r-xl: 32px;
}

/* ══ GLOBAL ══════════════════════════════════════════════════════════ */
*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
  font-family: var(--font-sans) !important;
  color: var(--text-primary) !important;
}

/* Animated mesh background */
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(ellipse 80% 50% at 10% 0%,   rgba(14,240,212,0.07) 0%, transparent 60%),
    radial-gradient(ellipse 60% 40% at 90% 20%,  rgba(13,189,255,0.06) 0%, transparent 55%),
    radial-gradient(ellipse 70% 60% at 50% 100%, rgba(167,139,250,0.05) 0%, transparent 60%),
    var(--bg-base) !important;
  background-attachment: fixed !important;
}

[data-testid="stHeader"] { display: none !important; }
#MainMenu, footer { visibility: hidden; }

.block-container {
  padding: 2rem 2.5rem 4rem !important;
  max-width: 1280px !important;
}

/* ══ SIDEBAR ══════════════════════════════════════════════════════════ */
[data-testid="stSidebar"] {
  background:
    radial-gradient(ellipse 100% 40% at 50% 0%, rgba(14,240,212,0.04) 0%, transparent 60%),
    rgba(7,13,24,0.95) !important;
  border-right: 1px solid var(--glass-border) !important;
  backdrop-filter: blur(20px) !important;
}
[data-testid="stSidebar"] > div:first-child { padding: 1.5rem 1.2rem !important; }

/* ══ TYPOGRAPHY ══════════════════════════════════════════════════════ */
h1,h2,h3 { font-family: var(--font-sans) !important; font-weight: 700 !important; }

.t-display {
  font-size: clamp(1.6rem, 3vw, 2.2rem);
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.1;
  background: var(--grad-hero);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
.t-label {
  font-family: var(--font-mono);
  font-size: 0.62rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--text-tertiary);
}
.t-step {
  font-family: var(--font-mono);
  font-size: 0.65rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
}
.t-body { font-size: 0.875rem; line-height: 1.65; color: var(--text-secondary); }

/* ══ GLASS CARD ══════════════════════════════════════════════════════ */
.glass {
  background: var(--glass-bg);
  border: 1px solid var(--glass-border);
  border-radius: var(--r-xl);
  backdrop-filter: blur(24px) saturate(1.3);
  -webkit-backdrop-filter: blur(24px) saturate(1.3);
  box-shadow: var(--shadow-md), inset 0 1px 0 rgba(255,255,255,0.05);
  padding: 28px 30px;
  margin-bottom: 20px;
  animation: fadeSlideUp 0.5s ease both;
}
.glass:hover {
  border-color: rgba(255,255,255,0.11);
  box-shadow: var(--shadow-lg), inset 0 1px 0 rgba(255,255,255,0.07);
  transition: border-color 0.3s ease, box-shadow 0.3s ease;
}
.glass-sm {
  background: var(--glass-bg);
  border: 1px solid var(--glass-border);
  border-radius: var(--r-lg);
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  padding: 18px 22px;
  margin-bottom: 14px;
}

/* ══ SECTION HEADER ══════════════════════════════════════════════════ */
.section-header {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 22px;
}
.step-pill {
  font-family: var(--font-mono);
  font-size: 0.6rem;
  font-weight: 500;
  letter-spacing: 0.15em;
  padding: 4px 10px;
  border-radius: 20px;
  text-transform: uppercase;
  white-space: nowrap;
}
.step-1 { background: rgba(14,240,212,0.12); color: #0ef0d4; border: 1px solid rgba(14,240,212,0.2); }
.step-2 { background: rgba(167,139,250,0.12); color: #a78bfa; border: 1px solid rgba(167,139,250,0.2); }
.step-3 { background: rgba(251,191,36,0.12);  color: #fbbf24; border: 1px solid rgba(251,191,36,0.2); }
.step-done { background: rgba(52,211,153,0.12); color: #34d399; border: 1px solid rgba(52,211,153,0.2); }

.section-title {
  font-size: 0.95rem;
  font-weight: 600;
  color: var(--text-primary);
  letter-spacing: -0.01em;
}
.section-line {
  flex: 1;
  height: 1px;
  background: linear-gradient(90deg, var(--glass-border) 0%, transparent 100%);
}

/* ══ HERO HEADER ══════════════════════════════════════════════════════ */
.hero-wrap {
  position: relative;
  padding: 36px 40px;
  border-radius: 28px;
  margin-bottom: 36px;
  overflow: hidden;
  border: 1px solid var(--glass-border);
  background: var(--glass-bg);
  backdrop-filter: blur(32px);
  box-shadow: var(--shadow-md);
  animation: fadeSlideUp 0.6s ease both;
}
.hero-glow {
  position: absolute;
  top: -80px; right: -80px;
  width: 320px; height: 320px;
  background: radial-gradient(circle, rgba(14,240,212,0.1) 0%, transparent 65%);
  pointer-events: none;
}
.hero-glow2 {
  position: absolute;
  bottom: -60px; left: -40px;
  width: 240px; height: 240px;
  background: radial-gradient(circle, rgba(167,139,250,0.07) 0%, transparent 65%);
  pointer-events: none;
}
.hero-eyebrow {
  font-family: var(--font-mono);
  font-size: 0.62rem;
  letter-spacing: 0.2em;
  text-transform: uppercase;
  color: #0ef0d4;
  margin-bottom: 10px;
  opacity: 0.8;
}
.hero-sub {
  font-size: 0.875rem;
  color: var(--text-secondary);
  margin-top: 8px;
  max-width: 520px;
  line-height: 1.6;
}
.hero-badge {
  display: inline-block;
  font-family: var(--font-mono);
  font-size: 0.58rem;
  letter-spacing: 0.15em;
  padding: 5px 14px;
  border-radius: 20px;
  background: rgba(255,107,107,0.12);
  border: 1px solid rgba(255,107,107,0.2);
  color: #ff8585;
  text-transform: uppercase;
  margin-top: 18px;
}

/* ══ STAT TILE ══════════════════════════════════════════════════════ */
.stat-tile {
  background: var(--glass-bg);
  border: 1px solid var(--glass-border);
  border-radius: var(--r-lg);
  padding: 22px 24px;
  position: relative;
  overflow: hidden;
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.stat-tile:hover {
  transform: translateY(-2px);
  box-shadow: var(--shadow-md);
}
.stat-tile-accent {
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 2px;
  border-radius: 2px 2px 0 0;
}
.stat-tile-label {
  font-family: var(--font-mono);
  font-size: 0.6rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--text-tertiary);
  margin-top: 6px;
}
.stat-tile-value {
  font-size: 1.9rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  margin-top: 4px;
  background: var(--grad-teal);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
.stat-tile-value.danger {
  background: var(--grad-rose);
  -webkit-background-clip: text;
  background-clip: text;
}
.stat-tile-value.success {
  background: var(--grad-sage);
  -webkit-background-clip: text;
  background-clip: text;
}

/* ══ PROB BARS ══════════════════════════════════════════════════════ */
.prob-list { display: flex; flex-direction: column; gap: 10px; }
.prob-row {
  display: grid;
  grid-template-columns: 158px 1fr 46px;
  align-items: center;
  gap: 12px;
}
.prob-name {
  font-size: 0.78rem;
  font-weight: 500;
  color: var(--text-primary);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.prob-hint {
  font-family: var(--font-mono);
  font-size: 0.6rem;
  color: var(--text-tertiary);
  display: block;
  margin-top: 1px;
}
.prob-track {
  height: 5px;
  background: rgba(255,255,255,0.05);
  border-radius: 8px;
  overflow: hidden;
}
.prob-fill {
  height: 100%;
  border-radius: 8px;
  transition: width 0.9s cubic-bezier(0.22,1,0.36,1);
}
.prob-fill.hi  { background: var(--grad-rose); box-shadow: 0 0 8px rgba(255,107,107,0.4); }
.prob-fill.md  { background: var(--grad-amber); }
.prob-fill.lo  { background: var(--grad-teal); }
.prob-pct {
  font-family: var(--font-mono);
  font-size: 0.68rem;
  color: var(--text-secondary);
  text-align: right;
}

/* ══ ALERT ══════════════════════════════════════════════════════════ */
.alert {
  display: flex;
  gap: 12px;
  align-items: flex-start;
  padding: 16px 20px;
  border-radius: var(--r-md);
  font-size: 0.84rem;
  line-height: 1.55;
  animation: fadeSlideUp 0.4s ease both;
  margin: 14px 0;
}
.alert-icon { font-size: 1rem; flex-shrink: 0; margin-top: 1px; }
.alert.info    { background:rgba(13,189,255,0.07); border:1px solid rgba(13,189,255,0.18); }
.alert.success { background:rgba(52,211,153,0.07); border:1px solid rgba(52,211,153,0.18); }
.alert.warn    { background:rgba(251,191,36,0.07); border:1px solid rgba(251,191,36,0.18); }
.alert.danger  { background:rgba(255,107,107,0.07); border:1px solid rgba(255,107,107,0.18); }

/* ══ SIDEBAR WIDGETS ══════════════════════════════════════════════════ */
.sb-logo {
  font-size: 1.05rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  padding: 6px 2px 22px;
  border-bottom: 1px solid var(--glass-border);
  margin-bottom: 22px;
  background: var(--grad-teal);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
.sb-section {
  font-family: var(--font-mono);
  font-size: 0.58rem;
  letter-spacing: 0.2em;
  text-transform: uppercase;
  color: var(--text-tertiary);
  margin: 20px 0 10px;
  padding-bottom: 6px;
  border-bottom: 1px solid var(--glass-border);
}
.risk-card {
  background: var(--glass-bg2);
  border: 1px solid var(--glass-border);
  border-radius: var(--r-md);
  padding: 16px 18px;
  margin-top: 12px;
  text-align: center;
}
.risk-label-text {
  font-family: var(--font-mono);
  font-size: 0.58rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--text-tertiary);
  margin-bottom: 6px;
}
.risk-value {
  font-size: 1.3rem;
  font-weight: 800;
  letter-spacing: -0.02em;
}

/* ══ STREAMLIT WIDGET OVERRIDES ══════════════════════════════════════ */
[data-testid="stWidgetLabel"] p,
.stSelectbox label p,
.stNumberInput label p,
.stFileUploader label p {
  font-family: var(--font-mono) !important;
  font-size: 0.63rem !important;
  letter-spacing: 0.15em !important;
  text-transform: uppercase !important;
  color: var(--text-tertiary) !important;
}

/* Select + input boxes */
div[data-baseweb="select"] > div {
  background: rgba(255,255,255,0.04) !important;
  border: 1px solid var(--glass-border) !important;
  border-radius: var(--r-sm) !important;
  color: var(--text-primary) !important;
  font-family: var(--font-sans) !important;
  font-size: 0.85rem !important;
  transition: border-color 0.2s;
}
div[data-baseweb="select"] > div:hover,
div[data-baseweb="select"] > div:focus-within {
  border-color: rgba(14,240,212,0.35) !important;
  box-shadow: 0 0 0 3px rgba(14,240,212,0.06) !important;
}
div[data-baseweb="input"] input {
  background: rgba(255,255,255,0.04) !important;
  border: 1px solid var(--glass-border) !important;
  border-radius: var(--r-sm) !important;
  color: var(--text-primary) !important;
  font-family: var(--font-sans) !important;
  font-size: 0.85rem !important;
}
div[data-baseweb="input"] input:focus {
  border-color: rgba(14,240,212,0.35) !important;
  box-shadow: 0 0 0 3px rgba(14,240,212,0.06) !important;
  outline: none !important;
}

/* File uploader */
[data-testid="stFileUploader"] section {
  background: rgba(255,255,255,0.02) !important;
  border: 1px dashed rgba(255,255,255,0.1) !important;
  border-radius: var(--r-lg) !important;
  transition: border-color 0.25s, background 0.25s;
}
[data-testid="stFileUploader"] section:hover {
  background: rgba(14,240,212,0.03) !important;
  border-color: rgba(14,240,212,0.25) !important;
}
[data-testid="stFileUploader"] section p {
  font-family: var(--font-sans) !important;
  font-size: 0.82rem !important;
  color: var(--text-secondary) !important;
}

/* Buttons */
.stButton > button {
  font-family: var(--font-sans) !important;
  font-weight: 600 !important;
  font-size: 0.82rem !important;
  border-radius: var(--r-sm) !important;
  padding: 10px 22px !important;
  border: none !important;
  letter-spacing: 0.01em !important;
  transition: all 0.22s ease !important;
  width: 100%;
}

/* Primary — Run */
div[data-testid="column"]:nth-child(1) .stButton > button {
  background: linear-gradient(135deg, #0ef0d4 0%, #0dbdff 100%) !important;
  color: #04080f !important;
  box-shadow: 0 4px 18px rgba(14,240,212,0.25) !important;
}
div[data-testid="column"]:nth-child(1) .stButton > button:hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 28px rgba(14,240,212,0.38) !important;
}

/* Secondary — Grad-CAM */
div[data-testid="column"]:nth-child(2) .stButton > button {
  background: rgba(167,139,250,0.12) !important;
  color: #a78bfa !important;
  border: 1px solid rgba(167,139,250,0.22) !important;
}
div[data-testid="column"]:nth-child(2) .stButton > button:hover {
  background: rgba(167,139,250,0.2) !important;
  transform: translateY(-1px) !important;
}

/* Tertiary — Export */
div[data-testid="column"]:nth-child(3) .stButton > button {
  background: rgba(52,211,153,0.1) !important;
  color: #34d399 !important;
  border: 1px solid rgba(52,211,153,0.2) !important;
}
div[data-testid="column"]:nth-child(3) .stButton > button:hover {
  background: rgba(52,211,153,0.18) !important;
  transform: translateY(-1px) !important;
}

/* Quaternary — Clear */
div[data-testid="column"]:nth-child(4) .stButton > button {
  background: rgba(255,107,107,0.08) !important;
  color: #ff8585 !important;
  border: 1px solid rgba(255,107,107,0.18) !important;
}
div[data-testid="column"]:nth-child(4) .stButton > button:hover {
  background: rgba(255,107,107,0.14) !important;
  transform: translateY(-1px) !important;
}

/* Download button */
.stDownloadButton > button {
  background: linear-gradient(135deg, rgba(52,211,153,0.2), rgba(5,150,105,0.2)) !important;
  color: #34d399 !important;
  border: 1px solid rgba(52,211,153,0.3) !important;
  border-radius: var(--r-sm) !important;
  font-family: var(--font-sans) !important;
  font-weight: 600 !important;
  font-size: 0.82rem !important;
  width: 100% !important;
  padding: 10px 22px !important;
}
.stDownloadButton > button:hover {
  background: linear-gradient(135deg, rgba(52,211,153,0.3), rgba(5,150,105,0.3)) !important;
  transform: translateY(-1px) !important;
}

/* Expander */
[data-testid="stExpander"] {
  background: var(--glass-bg) !important;
  border: 1px solid var(--glass-border) !important;
  border-radius: var(--r-md) !important;
  backdrop-filter: blur(12px) !important;
}
details summary span {
  font-family: var(--font-sans) !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  color: var(--text-secondary) !important;
}

/* Streamlit image */
[data-testid="stImage"] img {
  border-radius: var(--r-lg) !important;
  border: 1px solid var(--glass-border) !important;
}

/* Streamlit spinner */
[data-testid="stSpinner"] { color: var(--text-secondary) !important; }

/* Metric */
[data-testid="metric-container"] {
  background: var(--glass-bg) !important;
  border: 1px solid var(--glass-border) !important;
  border-radius: var(--r-lg) !important;
  padding: 18px 20px !important;
}
[data-testid="stMetricLabel"] { font-family: var(--font-mono) !important; font-size: 0.6rem !important; letter-spacing: 0.15em !important; color: var(--text-tertiary) !important; }
[data-testid="stMetricValue"] { font-family: var(--font-sans) !important; font-weight: 800 !important; color: var(--text-primary) !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: rgba(14,240,212,0.3); }

/* ══ ANIMATIONS ══════════════════════════════════════════════════════ */
@keyframes fadeSlideUp {
  from { opacity: 0; transform: translateY(14px); }
  to   { opacity: 1; transform: translateY(0); }
}
@keyframes pulseGlow {
  0%,100% { box-shadow: 0 0 0 0 rgba(14,240,212,0); }
  50%     { box-shadow: 0 0 18px 4px rgba(14,240,212,0.15); }
}
@keyframes shimmer {
  0%   { background-position: -400px 0; }
  100% { background-position: 400px 0; }
}
@keyframes rotate {
  from { transform: rotate(0deg); }
  to   { transform: rotate(360deg); }
}

.anim-delay-1 { animation-delay: 0.08s; }
.anim-delay-2 { animation-delay: 0.16s; }
.anim-delay-3 { animation-delay: 0.24s; }
.anim-delay-4 { animation-delay: 0.32s; }

/* ══ EMPTY STATE ══════════════════════════════════════════════════════ */
.empty-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 64px 32px;
  text-align: center;
  animation: fadeSlideUp 0.5s ease both;
}
.empty-icon {
  font-size: 3.2rem;
  margin-bottom: 16px;
  opacity: 0.2;
  animation: pulseGlow 3s ease-in-out infinite;
}
.empty-text {
  font-family: var(--font-mono);
  font-size: 0.7rem;
  letter-spacing: 0.12em;
  color: var(--text-tertiary);
  text-transform: uppercase;
  line-height: 1.8;
}

/* ══ DIVIDER ══════════════════════════════════════════════════════════ */
.fancy-divider {
  height: 1px;
  background: linear-gradient(90deg, transparent, var(--glass-border) 30%, var(--glass-border) 70%, transparent);
  margin: 28px 0;
}

/* ══ AI EXPLANATION ══════════════════════════════════════════════════ */
.ai-explanation {
  font-size: 0.855rem;
  line-height: 1.75;
  color: rgba(255,255,255,0.72);
  padding: 6px 2px;
  font-weight: 300;
}

/* ══ DISEASE TAG ══════════════════════════════════════════════════════ */
.disease-tags { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
.disease-tag {
  font-family: var(--font-mono);
  font-size: 0.65rem;
  padding: 5px 12px;
  border-radius: 20px;
  background: rgba(255,107,107,0.1);
  border: 1px solid rgba(255,107,107,0.2);
  color: #ffaaaa;
  letter-spacing: 0.05em;
}

/* ══ GRADCAM CAPTION ══════════════════════════════════════════════════ */
.gradcam-caption {
  font-family: var(--font-mono);
  font-size: 0.63rem;
  color: var(--text-tertiary);
  letter-spacing: 0.08em;
  line-height: 1.7;
  margin-top: 10px;
  padding: 12px 14px;
  background: rgba(255,255,255,0.02);
  border-radius: var(--r-sm);
  border: 1px solid var(--glass-border);
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════
#  CONFIG & LABELS
# ══════════════════════════════════════════════════════════════════════
BINARY_MODEL_PATH_STATE = "best_model.pth"
MULTI_MODEL_PATH        = "basemodel.h5"
LABELS_PATH             = "labels.json"
IMG_SIZE                = 224

DEFAULT_LABELS = [
    "Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
    "Emphysema","Fibrosis","Hernia","Infiltration","Mass",
    "Nodule","Pleural_Thickening","Pneumonia","Pneumothorax",
]
DISEASE_HINTS = {
    "Atelectasis":"partial collapse","Cardiomegaly":"enlarged heart",
    "Consolidation":"fluid-filled","Edema":"fluid buildup",
    "Effusion":"pleural fluid","Emphysema":"air-sac damage",
    "Fibrosis":"lung scarring","Hernia":"tissue protrusion",
    "Infiltration":"airspace opaque","Mass":"abnormal growth",
    "Nodule":"small growth","Pleural_Thickening":"pleural scar",
    "Pneumonia":"infection","Pneumothorax":"lung collapse",
}

def load_labels(path):
    if os.path.exists(path):
        try:
            with open(path) as f: return json.load(f)
        except: pass
    return DEFAULT_LABELS

LABELS = load_labels(LABELS_PATH)

# ══════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('<div class="sb-logo">🫁 PulmoScan AI</div>', unsafe_allow_html=True)

    st.markdown('<div class="sb-section">Patient · Lifestyle</div>', unsafe_allow_html=True)

    smoker     = st.selectbox("Smoking Status", ["Non-smoker","Current smoker","Former smoker"])
    cigarettes = 0
    if smoker != "Non-smoker":
        cigarettes = st.number_input("Cigarettes / day", 0, 100, 0)

    st.markdown('<div class="sb-section" style="margin-top:6px">Alcohol Intake</div>', unsafe_allow_html=True)
    drinker = st.selectbox("Drinking Status", ["Non-drinker","Social drinker","Regular drinker"])
    drinks  = 0
    if drinker != "Non-drinker":
        drinks = st.number_input("Drinks / month", 0, 200, 0)

    # Risk score
    risk_score = min((cigarettes // 5 if smoker != "Non-smoker" else 0) +
                     (drinks // 20   if drinker != "Non-drinker" else 0), 6)
    risk_labels = ["Low","Low-Mod","Moderate","Mod-High","High","High","Critical"]
    risk_colors = ["#34d399","#34d399","#fbbf24","#fb923c","#ff6b6b","#ff6b6b","#ff4040"]
    rl, rc = risk_labels[risk_score], risk_colors[risk_score]

    st.markdown(f"""
    <div class="risk-card">
        <div class="risk-label-text">Lifestyle Risk Index</div>
        <div class="risk-value" style="color:{rc}">{rl}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-family:'JetBrains Mono',monospace;font-size:0.62rem;
                color:rgba(255,255,255,0.22);line-height:1.9;padding:2px 2px">
    ⚠ FOR RESEARCH ONLY<br>
    Not a clinical diagnostic tool.<br>
    Always consult a radiologist.
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════
#  HERO
# ══════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero-wrap">
    <div class="hero-glow"></div>
    <div class="hero-glow2"></div>
    <div class="hero-eyebrow">Chest X-ray · Deep Learning Pipeline · v3.0</div>
    <div class="t-display">PulmoScan AI</div>
    <div class="hero-sub">
        Binary triage + 14-class pathology detection powered by EfficientNet-B0 and a Keras multi-label classifier.
        Upload a PA or AP chest radiograph to begin.
    </div>
    <span class="hero-badge">⚠ Research Use Only — Not for Clinical Decision Making</span>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════
#  IMPORTS (deferred to avoid load time)
# ══════════════════════════════════════════════════════════════════════
import torch
from torchvision import transforms, models
import torch.nn as nn
import tensorflow as tf

# ══════════════════════════════════════════════════════════════════════
#  PREPROCESS & MODELS
# ══════════════════════════════════════════════════════════════════════
val_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def preprocess_pil_for_keras(pil_img):
    img = pil_img.resize((IMG_SIZE, IMG_SIZE)).convert("RGB")
    arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, 0)

@st.cache_resource
def load_keras_model(path):
    return tf.keras.models.load_model(path, compile=False)

@st.cache_resource
def load_binary_pytorch(path):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_f  = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_f, 2)
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state, strict=False)
    model.eval()
    return model

def run_binary(model, pil):
    x = val_tfms(pil).unsqueeze(0)
    with torch.no_grad(): logits = model(x)
    lg = logits.numpy()[0]
    ex = np.exp(lg - np.max(lg)); pr = ex / ex.sum()
    return pr[0], pr[1]

def run_keras(model, pil):
    x    = preprocess_pil_for_keras(pil)
    pred = model.predict(x)
    return np.array(pred).squeeze()

def grad_cam(model, pil, class_idx=1):
    fmap = None; grad = None
    def fh(m,i,o): nonlocal fmap; fmap = o
    def bh(m,gi,go): nonlocal grad; grad = go[0]
    h1 = model.features.register_forward_hook(fh)
    h2 = model.features.register_full_backward_hook(bh)
    x  = val_tfms(pil).unsqueeze(0)
    model(x)[0, class_idx].backward()
    w   = grad.mean(dim=(2,3), keepdim=True)
    cam = (w * fmap).sum(1).squeeze().detach().numpy()
    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    h1.remove(); h2.remove()
    return cam

def get_llm_advice(diseases):
    prompt = f"""Chest X-ray AI detected: {', '.join(diseases)}.
Patient lifestyle — Smoker: {smoker}, {cigarettes} cigs/day. Drinker: {drinker}, {drinks} drinks/month.
Concisely explain each finding (1-2 sentences each), relate to lifestyle, give 3 actionable recommendations. Under 220 words, plain English."""
    r = ollama.chat(model="tinyllama", messages=[{"role":"user","content":prompt}])
    return r["message"]["content"]

# ══════════════════════════════════════════════════════════════════════
#  SECTION HELPER
# ══════════════════════════════════════════════════════════════════════
def section(step_label, step_cls, title):
    st.markdown(f"""
    <div class="section-header">
        <span class="step-pill {step_cls}">{step_label}</span>
        <span class="section-title">{title}</span>
        <span class="section-line"></span>
    </div>
    """, unsafe_allow_html=True)

def alert(kind, icon, body):
    st.markdown(f'<div class="alert {kind}"><span class="alert-icon">{icon}</span><span>{body}</span></div>',
                unsafe_allow_html=True)

def prob_bars(labels, preds, hints):
    rows = "".join(
        f"""<div class="prob-row anim-delay-{min(i%4+1,4)}">
              <div><span class="prob-name">{labels[i]}</span>
                   <span class="prob-hint">{hints.get(labels[i],'')}</span></div>
              <div class="prob-track">
                <div class="prob-fill {'hi' if preds[i]>=0.55 else 'md' if preds[i]>=0.3 else 'lo'}"
                     style="width:{preds[i]*100:.1f}%"></div>
              </div>
              <span class="prob-pct">{preds[i]*100:.0f}%</span>
            </div>"""
        for i in np.argsort(-preds)[:14]
    )
    st.markdown(f'<div class="glass" style="animation-delay:0.1s"><div class="prob-list">{rows}</div></div>',
                unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════
#  SECTION 1 — INPUT
# ══════════════════════════════════════════════════════════════════════
section("01  Input", "step-1", "Upload Chest X-ray")

col_up, col_act = st.columns([1.1, 1], gap="large")

with col_up:
    uploaded = st.file_uploader("Drop your X-ray image here (PNG / JPG)",
                                type=["png","jpg","jpeg"],
                                label_visibility="collapsed")
    if uploaded:
        pil = Image.open(uploaded).convert("RGB")
        st.image(pil, use_container_width=True)
        alert("info","🔍","Image loaded. Run the analysis pipeline to detect pathologies.")

with col_act:
    st.markdown('<div class="t-label" style="margin-bottom:14px">Actions</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1: run_btn       = st.button("▶ Analyse")
    with c2: show_gradcam  = st.button("🌡 Grad-CAM")
    with c3: download_csv  = st.button("↓ Export")
    with c4: clear_btn     = st.button("✕ Clear")

    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="glass-sm" style="animation:fadeSlideUp 0.5s ease both">
        <div class="t-label" style="margin-bottom:10px">Pipeline Overview</div>
        <div style="font-size:0.8rem;color:rgba(255,255,255,0.5);line-height:1.75">
            <span style="color:#0ef0d4;font-weight:600">Stage 1</span> — EfficientNet-B0 binary triage<br>
            <span style="color:#a78bfa;font-weight:600">Stage 2</span> — Keras 14-class multi-label<br>
            <span style="color:#fbbf24;font-weight:600">Stage 3</span> — TinyLlama clinical summary<br>
            <span style="color:#34d399;font-weight:600">Stage 4</span> — Grad-CAM attention map
        </div>
    </div>
    """, unsafe_allow_html=True)

    if clear_btn:
        st.session_state.clear()
        alert("success","✅","Session cleared.")

st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════
#  SECTION 2 — PROCESSING
# ══════════════════════════════════════════════════════════════════════
section("02  Processing", "step-2", "Model Inference")

if run_btn:
    if not uploaded:
        alert("warn","⚠️","Please upload an X-ray image before running the pipeline.")
    else:
        pil = Image.open(uploaded).convert("RGB")
        binary_model = load_binary_pytorch(BINARY_MODEL_PATH_STATE)

        with st.spinner("Stage 1 — Binary triage…"):
            nof, dis = run_binary(binary_model, pil)
        st.session_state.update({"nof": nof, "dis": dis})

        c_nof, c_dis = st.columns(2)
        with c_nof:
            st.markdown(f"""
            <div class="stat-tile anim-delay-1" style="animation:fadeSlideUp 0.4s ease both">
                <div class="stat-tile-accent" style="background:var(--grad-sage)"></div>
                <div class="stat-tile-label">No Finding Confidence</div>
                <div class="stat-tile-value {'success' if nof>0.5 else ''}">{nof*100:.1f}%</div>
            </div>""", unsafe_allow_html=True)
        with c_dis:
            st.markdown(f"""
            <div class="stat-tile anim-delay-2" style="animation:fadeSlideUp 0.4s ease both">
                <div class="stat-tile-accent" style="background:var(--grad-rose)"></div>
                <div class="stat-tile-label">Disease Probability</div>
                <div class="stat-tile-value {'danger' if dis>0.5 else ''}">{dis*100:.1f}%</div>
            </div>""", unsafe_allow_html=True)

        if dis <= 0.5:
            alert("success","✅","<strong>No significant pathology detected.</strong> Chest X-ray appears within normal limits.")
            st.session_state.pop("preds", None)
        else:
            alert("danger","⚠️","<strong>Abnormality detected.</strong> Proceeding to 14-class classification…")
            keras_model = load_keras_model(MULTI_MODEL_PATH)
            with st.spinner("Stage 2 — 14-class classification…"):
                preds = run_keras(keras_model, pil)
            st.session_state["preds"] = preds

st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════
#  SECTION 3 — RESULTS
# ══════════════════════════════════════════════════════════════════════
section("03  Results", "step-3", "Pathology Scores & Explanation")

if "preds" in st.session_state:
    preds  = st.session_state["preds"]
    idxs   = np.argsort(-preds)
    top    = [LABELS[i] for i in idxs[:3] if preds[i] > 0.2]

    # Disease tags
    if top:
        tags = "".join(f'<span class="disease-tag">{d}</span>' for d in top)
        st.markdown(f"""
        <div class="glass anim-delay-1" style="animation:fadeSlideUp 0.4s ease both;padding:20px 24px">
            <div class="t-label" style="margin-bottom:8px">Top Detections</div>
            <div class="disease-tags">{tags}</div>
        </div>""", unsafe_allow_html=True)

    # Prob bars
    prob_bars(LABELS, preds, DISEASE_HINTS)

    # AI explanation
    if top:
        st.markdown("""
        <div class="section-header" style="margin-top:8px">
            <span class="step-pill step-done">AI Explanation</span>
            <span class="section-title">Clinical Summary</span>
            <span class="section-line"></span>
        </div>""", unsafe_allow_html=True)

        with st.expander("📋  View AI-generated clinical summary", expanded=True):
            with st.spinner("Stage 3 — Generating explanation with TinyLlama…"):
                advice = get_llm_advice(top)
            st.markdown(f'<div class="ai-explanation">{advice.replace(chr(10),"<br>")}</div>',
                        unsafe_allow_html=True)

        alert("warn","⚠️","AI output is informational only. This does not replace a radiologist's report.")

elif show_gradcam or run_btn or download_csv:
    pass  # handled below / above
else:
    if "nof" not in st.session_state:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">🫁</div>
            <div class="empty-text">
                Upload an X-ray image<br>
                and click <strong style="color:rgba(14,240,212,0.7)">▶ Analyse</strong> to see results
            </div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════
#  GRAD-CAM
# ══════════════════════════════════════════════════════════════════════
if show_gradcam:
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
    section("04  Visual", "step-done", "Grad-CAM Attention Map")

    if not uploaded:
        alert("warn","⚠️","Upload an image first.")
    else:
        pil = Image.open(uploaded).convert("RGB")
        bm  = load_binary_pytorch(BINARY_MODEL_PATH_STATE)
        with st.spinner("Computing gradient-weighted class activation map…"):
            cam = grad_cam(bm, pil, class_idx=1)
        img_np   = np.array(pil.resize((IMG_SIZE, IMG_SIZE)))
        heatmap  = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap  = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay  = (0.5 * img_np + 0.5 * heatmap).astype(np.uint8)

        gc_col, _ = st.columns([1, 0.6])
        with gc_col:
            st.image(overlay, use_container_width=True)
            st.markdown("""
            <div class="gradcam-caption">
            🔴 Red / warm regions — highest contribution to disease prediction<br>
            🔵 Blue / cool regions — lower activation, less salient for classification<br>
            Generated from EfficientNet-B0 final convolutional feature maps via gradient weighting.
            </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════
#  CSV EXPORT
# ══════════════════════════════════════════════════════════════════════
if download_csv:
    if "nof" not in st.session_state:
        alert("warn","⚠️","Run the analysis pipeline first.")
    else:
        import pandas as pd
        rows = [{"Label":"No Finding","Probability":float(st.session_state["nof"])},
                {"Label":"Disease",   "Probability":float(st.session_state["dis"])}]
        if "preds" in st.session_state:
            for i,p in enumerate(st.session_state["preds"]):
                rows.append({"Label":LABELS[i],"Probability":float(p)})
        csv = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
        st.download_button("⬇  Download predictions.csv", csv,
                           "predictions.csv", mime="text/csv", use_container_width=True)