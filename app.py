import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

# ---------------------------------------------------------
# These must exactly match what you trained with in Colab
# ---------------------------------------------------------
CLASS_NAMES = [
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy',
]

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@st.cache_resource
def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    model.load_state_dict(torch.load('plant_disease_model.pth', map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])


def predict(image, model):
    img_tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        top_prob, top_idx = torch.max(probs, dim=0)
    return CLASS_NAMES[top_idx.item()], top_prob.item(), probs


def clean_name(cls):
    return cls.replace('Tomato___', '').replace('_', ' ')


st.set_page_config(page_title="Leaf Diagnostic", page_icon="\U0001F343", layout="centered")

# ---------------------------------------------------------
# Design system - lab diagnostic aesthetic
# ---------------------------------------------------------
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">

<style>
:root {
    --canvas: #F5F6F1;
    --ink: #1B2B22;
    --primary: #2F5D3A;
    --accent: #C08A28;
    --line: #D8DCCF;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: var(--ink);
}

.stApp {
    background-color: var(--canvas);
}

.block-container {
    max-width: 720px;
    padding-top: 2.5rem;
}

.diag-header {
    background: var(--primary);
    color: var(--canvas);
    padding: 2rem 2.25rem;
    border-radius: 4px;
    margin-bottom: 2rem;
}
.diag-header .eyebrow {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    opacity: 0.75;
    margin-bottom: 0.6rem;
}
.diag-header h1 {
    font-family: 'Fraunces', serif;
    font-weight: 600;
    font-size: 2.1rem;
    margin: 0 0 0.4rem 0;
    line-height: 1.15;
}
.diag-header p {
    font-family: 'Inter', sans-serif;
    font-size: 0.92rem;
    opacity: 0.85;
    margin: 0;
    max-width: 44ch;
}

.stFileUploader > div > div {
    background: #FFFFFF;
    border: 1.5px dashed var(--line);
    border-radius: 4px;
}
.stFileUploader label {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--ink) !important;
}

.specimen-frame {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 4px;
    padding: 1rem;
    margin: 1.5rem 0 0.5rem 0;
}
.specimen-frame img {
    display: block;
    max-height: 320px;
    width: auto;
    margin: 0 auto;
    border-radius: 2px;
    object-fit: contain;
}
.specimen-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #6B7566;
    margin-top: 0.75rem;
    text-align: center;
}

.report-card {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-left: 4px solid var(--primary);
    border-radius: 4px;
    padding: 1.5rem 1.75rem;
    margin-top: 1.5rem;
}
.report-card .eyebrow {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #6B7566;
    margin-bottom: 0.35rem;
}
.report-card h2 {
    font-family: 'Fraunces', serif;
    font-weight: 600;
    font-size: 1.6rem;
    margin: 0 0 1rem 0;
    color: var(--primary);
}

.gauge-row {
    display: flex;
    align-items: center;
    gap: 0.9rem;
    margin-top: 0.4rem;
}
.gauge-track {
    flex: 1;
    height: 8px;
    background: var(--line);
    border-radius: 4px;
    overflow: hidden;
    position: relative;
}
.gauge-fill {
    height: 100%;
    background: var(--accent);
    border-radius: 4px;
}
.gauge-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.95rem;
    font-weight: 500;
    color: var(--ink);
    min-width: 3.6rem;
    text-align: right;
}

.warn-note {
    font-family: 'Inter', sans-serif;
    font-size: 0.85rem;
    background: #FBF3E4;
    border: 1px solid #E8D2A0;
    color: #6B4E10;
    padding: 0.7rem 0.9rem;
    border-radius: 4px;
    margin-top: 1rem;
}

.breakdown-row {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.4rem 0;
    border-bottom: 1px solid var(--line);
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.82rem;
}
.breakdown-row:last-child { border-bottom: none; }
.breakdown-name {
    flex: 1;
    font-family: 'Inter', sans-serif;
    font-size: 0.85rem;
    color: var(--ink);
}
.breakdown-track {
    width: 110px;
    height: 5px;
    background: var(--line);
    border-radius: 3px;
    overflow: hidden;
}
.breakdown-fill {
    height: 100%;
    background: #9AA98F;
}
.breakdown-pct {
    width: 3.2rem;
    text-align: right;
    color: #6B7566;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="diag-header">
    <div class="eyebrow">Leaf Diagnostic &mdash; Tomato Pathology</div>
    <h1>Tomato Leaf Disease Classifier</h1>
    <p>Upload a close-up photo of a single leaf, isolated against a plain background.
    </p>
</div>
""", unsafe_allow_html=True)

model = load_model()

uploaded_file = st.file_uploader("Submit a leaf sample", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')

    st.markdown('<div class="specimen-frame">', unsafe_allow_html=True)
    st.image(image, width=280)
    st.markdown('<div class="specimen-label">Sample under review</div></div>', unsafe_allow_html=True)

    label, confidence, all_probs = predict(image, model)
    pct = confidence * 100

    st.markdown(f"""
    <div class="report-card">
        <div class="eyebrow">Diagnosis</div>
        <h2>{clean_name(label)}</h2>
        <div class="gauge-row">
            <div class="gauge-track"><div class="gauge-fill" style="width:{pct}%"></div></div>
            <div class="gauge-value">{pct:.1f}%</div>
        </div>
        {'<div class="warn-note">Low confidence &mdash;.</div>' if confidence < 0.5 else ''}
    </div>
    """, unsafe_allow_html=True)

    with st.expander("Full confidence breakdown"):
        rows = ""
        for cls, prob in sorted(zip(CLASS_NAMES, all_probs.tolist()), key=lambda x: -x[1]):
            p = prob * 100
            rows += f"""
            <div class="breakdown-row">
                <div class="breakdown-name">{clean_name(cls)}</div>
                <div class="breakdown-track"><div class="breakdown-fill" style="width:{p}%"></div></div>
                <div class="breakdown-pct">{p:.1f}%</div>
            </div>
            """
        st.markdown(rows, unsafe_allow_html=True)