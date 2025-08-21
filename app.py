from flask import Flask, render_template, request, send_file
from PIL import Image
import io
import numpy as np
import cv2

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return "No file uploaded"

    file = request.files["file"]
    method = request.form.get("method")  # get filter choice
    img = Image.open(file.stream).convert("RGB")
    img = np.array(img)

    # Apply selected filter
    if method == "gaussian":
        result = cv2.GaussianBlur(img, (5, 5), 0)
    elif method == "median":
        result = cv2.medianBlur(img, 5)
    elif method == "bilateral":
        result = cv2.bilateralFilter(img, 9, 75, 75)
    else:  # default = Non-Local Means
        result = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)

    # Convert back to file
    result_pil = Image.fromarray(result)
    img_io = io.BytesIO()
    result_pil.save(img_io, "PNG")
    img_io.seek(0)

    return send_file(img_io, mimetype="image/png")

if __name__ == "__main__":
    app.run(debug=True)
