"""
Step 3 - Recognize faces live from your webcam.

This loads the trained model ('face_model.keras') and the names
('labels.txt'), opens your webcam, finds faces, and writes the
predicted name above each face along with a confidence score.

Usage:
    python 3_recognize.py

Press 'q' to quit.
"""

import cv2
import numpy as np
import tensorflow as tf

IMG_SIZE = (160, 160)
CONFIDENCE_THRESHOLD = 0.6   # below this, label as "Unknown"

# Load the trained model and the list of names
model = tf.keras.models.load_model("face_model.keras")
with open("labels.txt") as f:
    class_names = [line.strip() for line in f if line.strip()]

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def main():
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Could not open the webcam.")
        return

    print("Starting live recognition. Press 'q' to quit.")

    while True:
        ok, frame = cam.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        for (x, y, w, h) in faces:
            face = frame[y:y + h, x:x + w]
            face = cv2.resize(face, IMG_SIZE)
            face_array = np.expand_dims(face, axis=0).astype("float32")

            preds = model.predict(face_array, verbose=0)[0]
            best = int(np.argmax(preds))
            confidence = float(preds[best])

            if confidence >= CONFIDENCE_THRESHOLD:
                label = f"{class_names[best]} ({confidence:.0%})"
                color = (0, 255, 0)
            else:
                label = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("Face Recognition - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
