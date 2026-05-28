from flask import Flask, render_template, request
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# =========================
# KONFIGURASI
# =========================
app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

MODEL_PATH = "model/model_daun_mangga_mobilenetv2.keras"
model = tf.keras.models.load_model(MODEL_PATH)

class_names = ["anthracnosa", "gall_midge", "healthy", "powdery_mildew"]

# =========================
# FUNGSI PREPROCESS IMAGE
# =========================
def prepare_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img_array

# =========================
# ROUTE UTAMA
# =========================
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    uploaded_file = None

    if request.method == "POST":
        file = request.files["image"]
        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            uploaded_file = filepath

            img = prepare_image(filepath)
            preds = model.predict(img)
            class_idx = np.argmax(preds)
            confidence = preds[0][class_idx] * 100
            prediction = f"{class_names[class_idx]} ({confidence:.2f}%)"

    return render_template("index.html", prediction=prediction, uploaded_file=uploaded_file)

# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)