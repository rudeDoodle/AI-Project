import hashlib
import io
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from ml.cnn_improved import FashionCNN
from ml.data_utils import CLASS_NAMES

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DB_PATH = Path(__file__).resolve().with_name("closet_inventory.sqlite3")
CNN_PATH = MODELS / "cnn_strict_no_tta.pt"
ML_PATH = MODELS / "traditional_model.joblib"
SCALER_PATH = MODELS / "standard_scaler.joblib"
NORMALIZATION_PATH = MODELS / "normalization.json"

st.set_page_config(page_title="ClosetAI", page_icon="👚", layout="wide")

PINK_BG = "#fff8fa"
PINK_SOFT = "#f4dce5"
PINK_DARK = "#32101f"

st.markdown(f"""
<style>
    .stApp, .stApp header, [data-testid="stBottom"] {{ background: {PINK_BG}; }}
    [data-testid="stSidebar"] {{ background: {PINK_SOFT}; }}
    .stApp {{ color: {PINK_DARK}; }}
    .stApp :is(h1, h2, h3, h4, p, label, li, th, td, small, [data-testid="stCaptionContainer"]),
    [data-baseweb="popover"] * {{
        font-family: "Times New Roman", Times, serif !important;
        color: {PINK_DARK} !important;
    }}
    [data-testid="stAlert"] {{
        background: #fff0f2 !important;
        border: 1px solid #8a2635 !important;
    }}
    [data-testid="stAlert"] [data-testid="stAlertContainer"] {{
        background: #fff0f2 !important;
    }}
    [data-testid="stAlert"] [data-testid="stAlertContainer"] * {{
        color: {PINK_DARK} !important;
    }}
    .stApp button, [data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"] {{
        background: #ffffff !important;
        border-color: {PINK_DARK} !important;
        color: {PINK_DARK} !important;
    }}
    [data-testid="stFileUploaderDropzone"] * {{
        color: {PINK_DARK} !important;
    }}
    [data-baseweb="popover"] ul, [data-baseweb="popover"] li {{
        background: #ffffff !important;
        color: {PINK_DARK} !important;
    }}
    .stApp button[kind="primary"], .stApp [data-testid="stBaseButton-primary"] {{
        background: {PINK_DARK} !important;
        border-color: {PINK_DARK} !important;
    }}
    .stApp button[kind="primary"] * , .stApp [data-testid="stBaseButton-primary"] * {{
        color: white !important;
    }}
    div.stButton > button {{ border-radius: 12px; min-height: 3rem; font-weight: 700; }}
    .hero {{ padding: 1.5rem 1.8rem; border-radius: 18px; background: #ffffff; border: 1px solid {PINK_DARK}; }}
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"],
    [data-testid="stTable"], [data-testid="stDataFrame"] {{
        color: {PINK_DARK} !important;
    }}
    [data-testid="stTable"] {{ background: #ffffff; }}
</style>
""", unsafe_allow_html=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "text.color": PINK_DARK,
    "axes.labelcolor": PINK_DARK,
    "axes.edgecolor": PINK_DARK,
    "xtick.color": PINK_DARK,
    "ytick.color": PINK_DARK,
    "figure.facecolor": PINK_BG,
    "axes.facecolor": PINK_BG,
})


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS garments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            label TEXT NOT NULL,
            image BLOB,
            cnn_label TEXT,
            cnn_conf REAL,
            ml_label TEXT,
            ml_conf REAL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn


def add_garment(label, image_bytes, cnn_label, cnn_conf, ml_label=None, ml_conf=None):
    with db() as conn:
        conn.execute(
            """INSERT INTO garments
               (label, image, cnn_label, cnn_conf, ml_label, ml_conf, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                label,
                image_bytes,
                cnn_label,
                cnn_conf,
                ml_label,
                ml_conf,
                datetime.now().isoformat(timespec="seconds"),
            ),
        )


def get_inventory():
    with db() as conn:
        return pd.read_sql_query("SELECT * FROM garments ORDER BY id DESC", conn)


def delete_garment(item_id):
    with db() as conn:
        conn.execute("DELETE FROM garments WHERE id = ?", (int(item_id),))


@st.cache_resource
def load_cnn():
    if not CNN_PATH.is_file():
        raise FileNotFoundError(f"CNN checkpoint not found: {CNN_PATH}")
    model = FashionCNN(
        num_classes=len(CLASS_NAMES), n_blocks=3, use_bn=True, dropout=0.25
    )
    state = torch.load(CNN_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


@st.cache_resource
def load_scaler():
    import joblib

    if not SCALER_PATH.is_file():
        raise FileNotFoundError(f"Traditional-model scaler not found: {SCALER_PATH}")
    return joblib.load(SCALER_PATH)


@st.cache_resource
def load_optional_ml():
    import joblib

    if not ML_PATH.is_file():
        raise FileNotFoundError(f"Traditional model not found: {ML_PATH}")
    return joblib.load(ML_PATH)


def preprocess_image(image):
    image = image.convert("L")
    image.thumbnail((28, 28), Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.uint8)
    border = np.concatenate((array[0], array[-1], array[:, 0], array[:, -1]))
    background = int(np.median(border))
    if background > 127:
        array = 255 - array
        background = 255 - background

    canvas = np.full((28, 28), background, dtype=np.uint8)
    height, width = array.shape
    canvas[(28 - height) // 2:(28 - height) // 2 + height,
           (28 - width) // 2:(28 - width) // 2 + width] = array

    with NORMALIZATION_PATH.open(encoding="utf-8") as file:
        normalization = json.load(file)
    cnn_input = (
        (canvas.astype(np.float32) / 255.0 - normalization["mean"])
        / normalization["std"]
    ).reshape(1, 1, 28, 28)
    ml_input = canvas.reshape(1, -1).astype(np.float32) / 255.0
    ml_input = load_scaler().transform(ml_input).astype(np.float32)
    return torch.from_numpy(cnn_input), ml_input


@torch.inference_mode()
def predict_cnn(image):
    model = load_cnn()
    cnn_input, _ = preprocess_image(image)
    probabilities = torch.softmax(model(cnn_input), dim=1)[0].numpy()
    index = int(np.argmax(probabilities))
    return index, float(probabilities[index]), probabilities


def go_to(page):
    st.session_state.page = page


def toggle_category(category):
    current = st.session_state.get("open_category")
    st.session_state.open_category = None if current == category else category


def show_items(items, category):
    with st.container(border=True):
        if items.empty:
            st.info(f"No items saved under {category} yet.")
            return
        columns = st.columns(3)
        for index, (_, item) in enumerate(items.iterrows()):
            with columns[index % 3]:
                if item["image"]:
                    st.image(Image.open(io.BytesIO(item["image"])), use_container_width=True)
                st.caption(datetime.fromisoformat(item["created_at"]).strftime("%d %b %Y, %H:%M"))
                st.button(
                    "Remove item",
                    key=f"delete_{item['id']}",
                    on_click=delete_garment,
                    args=(item["id"],),
                    use_container_width=True,
                )


def inventory_page():
    st.title("👚 My inventory")
    data = get_inventory()
    st.caption(f"{len(data)} item(s) total. Press a category to open or close it.")
    counts = data["label"].value_counts().to_dict()
    opened = st.session_state.get("open_category")

    for start in range(0, len(CLASS_NAMES), 2):
        columns = st.columns(2)
        for column, category in zip(columns, CLASS_NAMES[start:start + 2]):
            column.button(
                f"{category} ({counts.get(category, 0)})",
                key=f"category_{category}",
                on_click=toggle_category,
                args=(category,),
                type="primary" if category == opened else "secondary",
                use_container_width=True,
            )
        if opened in CLASS_NAMES[start:start + 2]:
            show_items(data[data["label"] == opened], opened)


def stats_page():
    st.title("📊 Wardrobe statistics")
    data = get_inventory()
    if data.empty:
        st.info("Add some clothing items to see your statistics.")
        return

    counts = data["label"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    first, second = st.columns(2)
    first.metric("Total clothing items", len(data))
    second.metric("Different categories", int((counts > 0).sum()))
    st.subheader("Inventory by clothing type")
    figure, axis = plt.subplots(figsize=(8, 5))
    nonzero = counts[counts > 0]
    axis.pie(
        nonzero.values,
        labels=nonzero.index,
        autopct="%1.1f%%",
        startangle=90,
        colors=[
            "#f8a5c2", "#f78fb3", "#e66797", "#cf6a87", "#fbc4d6",
            "#d980a6", "#f3a6b9", "#c95b8c", "#ffb8cf", "#e58fb0",
        ],
    )
    axis.axis("equal")
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)

    st.subheader("Model prediction statistics")
    st.caption("These are saved predictions, not model-accuracy charts.")
    for column, title in (
        ("cnn_label", "CNN"),
        ("ml_label", "Traditional ML"),
    ):
        if data[column].dropna().empty:
            st.warning(f"{title}: no prediction history available yet.")
            continue
        st.markdown(f"**{title}**")
        model_counts = data[column].dropna().value_counts().reindex(CLASS_NAMES, fill_value=0)
        shown = model_counts[model_counts > 0]
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.barh(shown.index, shown.values, color="#8a2635")
        axis.xaxis.get_major_locator().set_params(integer=True)
        st.pyplot(figure, use_container_width=True)
        plt.close(figure)
    st.subheader("Items by category")
    st.table(counts.rename("Items").to_frame())


def upload_page():
    st.title("📷 Upload clothing image")
    st.write("Upload one clothing item to get predictions from both trained models.")
    file = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "webp"])
    if not file:
        st.info("Supported formats: PNG, JPG, JPEG and WEBP.")
        return

    raw = file.getvalue()
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    left, right = st.columns([1, 1.15])
    with left:
        st.image(image, caption="Uploaded image", use_container_width=True)
    with right:
        try:
            cnn_index, cnn_conf, probabilities = predict_cnn(image)
            cnn_label = CLASS_NAMES[cnn_index]
            st.subheader("Model 1 · CNN")
            st.success(f"Prediction: **{cnn_label}**")
            st.metric("Confidence", f"{cnn_conf * 100:.1f}%")
            top = np.argsort(probabilities)[::-1][:3]
            st.caption("Top predictions")
            st.table(pd.DataFrame({
                "Clothing type": [CLASS_NAMES[index] for index in top],
                "Confidence": [f"{probabilities[index] * 100:.1f}%" for index in top],
            }).set_index("Clothing type"))
        except Exception as error:
            st.error(f"CNN prediction failed: {error}")
            return

        ml_label, ml_conf = None, None
        st.subheader("Model 2 · Traditional ML")
        try:
            model = load_optional_ml()
            _, ml_input = preprocess_image(image)
            prediction = model.predict(ml_input)[0]
            ml_index = int(prediction)
            ml_label = CLASS_NAMES[ml_index]
            if hasattr(model, "predict_proba"):
                ml_conf = float(np.max(model.predict_proba(ml_input)[0]))
            st.success(f"Prediction: **{ml_label}**")
            if ml_conf is not None:
                st.metric("Confidence", f"{ml_conf * 100:.1f}%")
        except Exception as error:
            st.error(f"Traditional model could not run from {ML_PATH}: {error}")

        if ml_label:
            if cnn_label == ml_label:
                st.success("Both models agree.")
            else:
                st.info("The models predict different clothing categories.")
        st.divider()
        image_id = hashlib.md5(raw).hexdigest()
        answer = st.radio(
            f"Is the guess **{cnn_label}** correct?",
            ["Yes, it's correct", "No, it's wrong"],
            index=None,
            key=f"answer_{image_id}",
        )
        chosen = None
        if answer == "Yes, it's correct":
            chosen = cnn_label
        elif answer == "No, it's wrong":
            chosen = st.selectbox(
                "Choose the correct category",
                [name for name in CLASS_NAMES if name != cnn_label],
                index=None,
                placeholder="Pick a category",
                key=f"correct_{image_id}",
            )
        if st.button(
            "＋ Save to inventory",
            type="primary",
            disabled=chosen is None,
            use_container_width=True,
        ):
            add_garment(chosen, raw, cnn_label, cnn_conf, ml_label, ml_conf)
            st.success(f"Saved as {chosen}.")
            st.toast("Added to your wardrobe!")


def home_page():
    st.markdown("""
    <div class="hero">
      <h1>ClosetAI</h1>
      <p>Your smart wardrobe · Recognize, organize and understand your clothes.</p>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    data = get_inventory()
    st.caption(f"Your wardrobe currently contains **{len(data)}** saved item(s).")
    first, second, third = st.columns(3)
    first.button(
        "📷  Upload image", use_container_width=True, type="primary",
        on_click=go_to, args=("Upload image",),
    )
    second.button(
        "👚  Check inventory", use_container_width=True,
        on_click=go_to, args=("Inventory",),
    )
    third.button(
        "📊  Check stats", use_container_width=True,
        on_click=go_to, args=("Statistics",),
    )
    st.write("")
    st.image(
        "https://images.unsplash.com/photo-1490481651871-ab68de25d43d?w=1400",
        use_container_width=True,
    )
    st.caption("Upload a clothing photo, save the recognized item, and build your digital wardrobe.")


if "page" not in st.session_state:
    st.session_state.page = "Home"

with st.sidebar:
    st.title("ClosetAI")
    st.caption("WARDROBE ASSISTANT")
    for name, target in (
        ("Home", "Home"),
        ("Upload image", "Upload image"),
        ("Check inventory", "Inventory"),
        ("Stats", "Statistics"),
    ):
        st.button(
            name,
            key=f"nav_{target}",
            on_click=go_to,
            args=(target,),
            type="primary" if st.session_state.page == target else "secondary",
            use_container_width=True,
        )
    st.divider()
    st.caption("CNN checkpoint: " + ("✓ found" if CNN_PATH.is_file() else "✕ missing"))
    st.caption("Traditional model: " + ("✓ found" if ML_PATH.is_file() else "✕ missing"))

if st.session_state.page == "Home":
    home_page()
elif st.session_state.page == "Upload image":
    upload_page()
elif st.session_state.page == "Inventory":
    inventory_page()
else:
    stats_page()
