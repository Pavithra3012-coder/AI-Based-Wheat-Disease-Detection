# ============================================================
# WHEAT DISEASE DETECTION SYSTEM
# Flask Application
# ============================================================

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    send_from_directory
)

from werkzeug.utils import secure_filename

from pathlib import Path

import json
import numpy as np
import tensorflow as tf


# ============================================================
# 1. APPLICATION SETUP
# ============================================================

app = Flask(__name__)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_DIR = PROJECT_DIR / "models"
UPLOAD_FOLDER = PROJECT_DIR / "uploads"

MODEL_PATH = MODEL_DIR / "wheat_disease_model.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"


# Create uploads folder if it doesn't exist
UPLOAD_FOLDER.mkdir(exist_ok=True)


# Flask upload configuration
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

# Maximum upload size = 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


# ============================================================
# 3. ALLOWED IMAGE EXTENSIONS
# ============================================================

ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "webp"
}


# ============================================================
# 4. IMAGE SETTINGS
# ============================================================

IMAGE_SIZE = (224, 224)


# ============================================================
# 5. LOAD TRAINED MODEL
# ============================================================

print("=" * 70)
print("WHEAT DISEASE DETECTION SYSTEM")
print("=" * 70)

print("\nLoading trained model...")

try:

    model = tf.keras.models.load_model(MODEL_PATH)

    print("Model loaded successfully.")

except Exception as error:

    print("\nERROR: Could not load model.")
    print(error)

    model = None


# ============================================================
# 6. LOAD CLASS NAMES
# ============================================================

print("\nLoading class names...")

try:

    with open(CLASS_NAMES_PATH, "r") as file:

        class_names = json.load(file)

    print("Classes loaded successfully.")

except Exception as error:

    print("\nERROR: Could not load class names.")
    print(error)

    class_names = [
        "BrownRust",
        "Healthy",
        "Mildew",
        "Septoria",
        "YellowRust"
    ]


print("\nClasses:")

for index, class_name in enumerate(class_names):

    print(f"{index}: {class_name}")


# ============================================================
# 7. CHECK ALLOWED FILE
# ============================================================

def allowed_file(filename):

    if not filename:
        return False

    if "." not in filename:
        return False

    extension = filename.rsplit(".", 1)[1].lower()

    return extension in ALLOWED_EXTENSIONS


# ============================================================
# 8. LOAD AND PREPARE IMAGE
# ============================================================

def prepare_image(image_path):

    """
    Loads an image and prepares it for the trained model.

    The MobileNetV2 preprocessing is already included
    inside the trained model, so we only resize and
    convert the image to an array here.
    """

    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE
    )

    image_array = tf.keras.utils.img_to_array(image)

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ============================================================
# 9. PREDICT DISEASE
# ============================================================

def predict_disease(image_path):

    if model is None:

        raise RuntimeError(
            "Trained model could not be loaded."
        )

    # Prepare image
    image_array = prepare_image(image_path)

    # Make prediction
    predictions = model.predict(
        image_array,
        verbose=0
    )

    # Get predicted class index
    predicted_index = int(
        np.argmax(predictions[0])
    )

    # Get confidence
    confidence = float(
        predictions[0][predicted_index] * 100
    )

    # Get class name
    predicted_class = class_names[
        predicted_index
    ]

    return predicted_class, confidence


# ============================================================
# 10. HOME PAGE
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ============================================================
# 11. PREDICTION ROUTE
# ============================================================

@app.route(
    "/predict",
    methods=["GET", "POST"]
)
def predict():

    # --------------------------------------------------------
    # GET REQUEST
    # --------------------------------------------------------

    if request.method == "GET":

        return redirect(
            url_for("home")
        )


    # --------------------------------------------------------
    # CHECK IMAGE FILE
    # --------------------------------------------------------

    if "file" not in request.files:

        return render_template(
            "index.html",
            error="Please select a wheat leaf image."
        )


    file = request.files["file"]


    # --------------------------------------------------------
    # CHECK FILE NAME
    # --------------------------------------------------------

    if file.filename == "":

        return render_template(
            "index.html",
            error="Please select an image before uploading."
        )


    # --------------------------------------------------------
    # CHECK FILE TYPE
    # --------------------------------------------------------

    if not allowed_file(file.filename):

        return render_template(
            "index.html",
            error=(
                "Invalid file type. "
                "Please upload JPG, JPEG, PNG or WEBP image."
            )
        )


    # --------------------------------------------------------
    # SECURE FILE NAME
    # --------------------------------------------------------

    filename = secure_filename(
        file.filename
    )


    # --------------------------------------------------------
    # SAVE IMAGE
    # --------------------------------------------------------

    image_path = (
        UPLOAD_FOLDER / filename
    )


    try:

        file.save(image_path)

        print("\n" + "=" * 70)
        print("NEW IMAGE RECEIVED")
        print("=" * 70)

        print("Image:")
        print(filename)


        # ----------------------------------------------------
        # PREDICT DISEASE
        # ----------------------------------------------------

        disease, confidence = predict_disease(
            image_path
        )


        print("\nPrediction:")
        print(disease)

        print(
            f"Confidence: {confidence:.2f}%"
        )


        # ----------------------------------------------------
        # SEND RESULT TO RESULT.HTML
        # ----------------------------------------------------

        return render_template(

            "result.html",

            prediction=disease,

            confidence=round(
                confidence,
                2
            ),

            image_file=filename
        )


    except Exception as error:

        print("\nPrediction error:")
        print(error)

        return render_template(
            "index.html",
            error=(
                "An error occurred while "
                "processing the image. "
                "Please try again."
            )
        )


# ============================================================
# 12. SERVE UPLOADED IMAGES
# ============================================================

@app.route(
    "/uploads/<filename>"
)
def uploaded_file(filename):

    return send_from_directory(

        app.config["UPLOAD_FOLDER"],

        filename
    )


# ============================================================
# 13. HANDLE LARGE FILES
# ============================================================

@app.errorhandler(413)
def request_entity_too_large(error):

    return render_template(

        "index.html",

        error=(
            "The uploaded image is too large. "
            "Please upload an image smaller than 10 MB."
        )

    ), 413


# ============================================================
# 14. HANDLE GENERAL ERRORS
# ============================================================

@app.errorhandler(404)
def page_not_found(error):

    return render_template(

        "index.html",

        error="Page not found."

    ), 404


# ============================================================
# 15. START FLASK SERVER
# ============================================================

if __name__ == "__main__":

    print("\n")
    print("=" * 70)
    print("WHEAT DISEASE DETECTION SYSTEM")
    print("=" * 70)

    print("\nStarting Flask server...")

    print(
        "\nOpen http://127.0.0.1:5000 "
        "in your browser."
    )

    print("=" * 70)


    app.run(

        host="127.0.0.1",

        port=5000,

        debug=True

    )