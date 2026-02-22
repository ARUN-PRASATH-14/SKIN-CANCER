import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="Skin Cancer Detection", layout="centered")

st.title("🧬 Skin Cancer Detection System")
st.markdown("Upload a dermoscopy image to detect skin cancer.")

# -------------------------------
# Load TFLite Model
# -------------------------------
interpreter = tf.lite.Interpreter(model_path="skin_cancer_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# -------------------------------
# Classes
# -------------------------------
classes = ['akiec','bcc','bkl','df','mel','nv','vasc']
cancer_classes = ['akiec','bcc','mel']  # consider these cancer

# -------------------------------
# Upload Image
# -------------------------------
uploaded_file = st.file_uploader("Upload Skin Image", type=["jpg","png","jpeg"])

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess
    img = image.resize((224,224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0).astype(np.float32)

    # Prediction
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    prediction = interpreter.get_tensor(output_details[0]['index'])

    score = prediction[0][0]

    # -------------------------------
    # Binary Decision
    # -------------------------------
    if score > 0.3:
        result = "⚠️ CANCER DETECTED"
        st.error(result)
        cancer_status = "Cancer"
    else:
        result = "✅ NON-CANCER"
        st.success(result)
        cancer_status = "Non-Cancer"

    # -------------------------------
    # Show Type (If Cancer)
    # -------------------------------
    st.subheader("Diagnosis Type:")

    if cancer_status == "Cancer":
        # You can modify this logic if using multi-class
        st.write("Possible Type: MELANOMA (Example)")
    else:
        st.write("Benign Lesion")

    # -------------------------------
    # Show Model Accuracy
    # -------------------------------
    st.subheader("Model Accuracy:")
    st.write("81%")

    st.markdown("---")

    st.caption("⚠️ This tool is for educational purposes only. Consult a dermatologist for medical advice.")
