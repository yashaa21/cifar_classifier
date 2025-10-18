import streamlit as st
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="CIFAR-10 Model Comparison", layout="wide")

# ---------------------------
# Utility functions
# ---------------------------

@st.cache_resource
def load_all_models():
    cnn = load_model("models/custom_cnn.h5")
    vgg = load_model("models/vgg16_scratch.h5")
    resnet = load_model("models/resnet18_scratch.h5")
    return cnn, vgg, resnet

@st.cache_data
def load_cifar10_data():
    from src.data_loader import load_data
    (_, _), (x_test, y_test) = load_data()
    y_true = np.argmax(y_test, axis=1)
    return x_test, y_true

@st.cache_data
def evaluate_model(model, x_test, y_true):
    """Return accuracy, classification report, confusion matrix, and predictions."""
    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)
    return acc, report, cm, y_pred


# ---------------------------
# Load models and data
# ---------------------------

try:
    cnn_model, vgg_model, resnet_model = load_all_models()
    models = {"Custom CNN": cnn_model, "VGG16": vgg_model, "ResNet18": resnet_model}
except Exception as e:
    st.error(f"❌ Error loading models: {e}")
    st.stop()

labels = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']

try:
    x_test, y_true = load_cifar10_data()
except Exception as e:
    st.error(f"❌ Error loading CIFAR-10 data: {e}")
    st.stop()


# ---------------------------
# Evaluate all models
# ---------------------------

st.title("🚀 CIFAR-10 Image Classifier & Model Comparison")
st.write("Compare predictions and evaluation metrics of **Custom CNN**, **VGG16**, and **ResNet18** models.")

metrics = {}
predictions = {}

st.info("⏳ Evaluating models on CIFAR-10 test set... (cached for later runs)")

for name, model in models.items():
    acc, report, cm, y_pred = evaluate_model(model, x_test, y_true)
    metrics[name] = {"accuracy": acc, "report": report, "cm": cm}
    predictions[name] = y_pred

st.success("✅ Evaluation complete!")


# ---------------------------
# Display Evaluation Metrics
# ---------------------------

st.header("📊 Model Evaluation Metrics")

for name, info in metrics.items():
    st.subheader(f"🔹 {name}")
    st.write(f"**Accuracy:** {info['accuracy']:.4f}")

    col1, col2 = st.columns([1.2, 1])
    with col1:
        report_df = pd.DataFrame(info["report"]).transpose()
        st.dataframe(report_df.style.highlight_max(axis=0))
    with col2:
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(info["cm"], annot=False, cmap="Blues", cbar=True, ax=ax)
        ax.set_title(f"Confusion Matrix - {name}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        st.pyplot(fig)

st.markdown("---")


# ---------------------------
# Correlation Matrix
# ---------------------------

st.subheader("🔗 Correlation Between Model Predictions")

# Convert to DataFrame for corr()
pred_df = pd.DataFrame(predictions)
corr_matrix = pred_df.corr()

fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", xticklabels=models.keys(), yticklabels=models.keys(), ax=ax)
ax.set_title("Prediction Correlation Matrix")
st.pyplot(fig)

st.markdown("---")


# ---------------------------
# Image Upload & Predictions
# ---------------------------

st.header("🖼️ Upload Images for Classification")
uploaded_files = st.file_uploader("Upload one or multiple images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

if uploaded_files:
    st.info(f"📂 {len(uploaded_files)} image(s) uploaded.")
    for uploaded_file in uploaded_files:
        image = Image.open(uploaded_file).convert("RGB").resize((32, 32))
        img_array = np.array(image) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predictions
        preds = {
            "Custom CNN": cnn_model.predict(img_array, verbose=0),
            "VGG16": vgg_model.predict(img_array, verbose=0),
            "ResNet18": resnet_model.predict(img_array, verbose=0),
        }

        st.image(image, caption=f"🖼️ {uploaded_file.name}", width=150)
        st.write("**Model Predictions:**")
        for model_name, pred in preds.items():
            label = labels[np.argmax(pred)]
            confidence = np.max(pred) * 100
            st.write(f"🔹 {model_name}: **{label}** ({confidence:.2f}%)")
        st.markdown("---")

else:
    st.warning("📁 Please upload at least one image to see model predictions.")