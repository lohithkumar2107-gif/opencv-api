from flask import Flask, request, jsonify
import cv2
import numpy as np

app = Flask(__name__)

# Load face detection model
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

@app.route("/detect", methods=["POST"])
def detect():
    # Get file from POST request
    file = request.files.get("file")
    if file is None:
        return jsonify({"error": "No file provided"}), 400

    # Convert file to OpenCV image
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    # Detect faces
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    # Prepare response
    results = []
    for (x, y, w, h) in faces:
        results.append({
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h)
        })

    return jsonify({
        "faces_detected": len(results),
        "face_boxes": results
    })

@app.route("/", methods=["GET"])
def home():
    return "Face Detection API is running!"

if __name__ == "__main__":
    app.run(debug=True)
