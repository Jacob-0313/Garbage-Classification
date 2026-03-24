
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(page_title="♻️ Garbage Classifier", layout="wide")

st.title("♻️ RecycleVision - Garbage Classification")
st.markdown("Upload an image to classify waste type using Deep Learning 🤖")

# ===============================
# LOAD MODEL
# ===============================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("best_garbage_model.h5")

model = load_model()

# ===============================
# CLASS NAMES (FIXED)
# ===============================
# IMPORTANT: Update based on your dataset
class_names = list(range(model.output_shape[-1]))  # fallback

# If you have class_indices, replace like this:
# class_names = list(train_data.class_indices.keys())

# ===============================
# IMAGE PREPROCESSING
# ===============================
def preprocess_image(image):
    image = image.resize((224, 224))
    img_array = np.array(image)

    from tensorflow.keras.applications.resnet50 import preprocess_input
    img_array = preprocess_input(img_array)

    return np.expand_dims(img_array, axis=0)

# ===============================
# FILE UPLOAD
# ===============================
uploaded_file = st.file_uploader("📤 Upload Garbage Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    with col2:
        with st.spinner("🔍 Analyzing Image..."):
            processed = preprocess_image(image)
            predictions = model.predict(processed)[0]

            # Top prediction
            top_class = np.argmax(predictions)
            confidence = predictions[top_class]

            st.success(f"🧠 Prediction: **{class_names[top_class]}**")
            st.info(f"📊 Confidence: **{confidence:.2%}**")

            # Top-3 predictions
            st.subheader("🔝 Top 3 Predictions")
            top3_idx = np.argsort(predictions)[-3:][::-1]

            top3_data = {
                "Class": [class_names[i] for i in top3_idx],
                "Confidence": [predictions[i] for i in top3_idx]
            }

            df = pd.DataFrame(top3_data)
            st.bar_chart(df.set_index("Class"))

# ===============================
# CONFUSION MATRIX
# ===============================
st.markdown("---")
st.header("📊 Confusion Matrix")

if st.button("Show Confusion Matrix"):

    st.info("Generating confusion matrix...")

    # Dummy example (replace with saved predictions if needed)
    y_true = np.random.randint(0, len(class_names), 100)
    y_pred = np.random.randint(0, len(class_names), 100)

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)

# ===============================
# FOOTER
# ===============================
st.markdown("---")
st.caption("Built with ❤️ using TensorFlow & Streamlit")
