"""
Step 1 - Collect face images for one person.

Run this once for EACH person you want the model to recognize.
It opens your webcam, detects your face, and saves cropped face images
into dataset/<person_name>/.

Usage:
    python 1_collect_faces.py

You will be asked for a name. Look at the camera and move your head a
little (left, right, up, down) so the model sees different angles.
Press 'q' to stop early. By default it collects 100 images.
"""

import cv2
import os

# How many face images to capture per person
NUM_IMAGES = 100
DATASET_DIR = "dataset"

# OpenCV's built-in face detector (Haar cascade) - finds WHERE a face is.
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def main():
    person_name = input("Enter the person's name (e.g. ali): ").strip().lower()
    if not person_name:
        print("Name cannot be empty.")
        return

    save_dir = os.path.join(DATASET_DIR, person_name)
    os.makedirs(save_dir, exist_ok=True)

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Could not open the webcam.")
        return

    print(f"Collecting {NUM_IMAGES} images for '{person_name}'. Look at the camera.")
    count = 0

    while count < NUM_IMAGES:
        ok, frame = cam.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        for (x, y, w, h) in faces:
            # Crop just the face region and save it
            face = frame[y:y + h, x:x + w]
            face = cv2.resize(face, (160, 160))
            count += 1
            cv2.imwrite(os.path.join(save_dir, f"{count}.jpg"), face)

            # Draw a rectangle so you can see what is being captured
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{count}/{NUM_IMAGES}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Collecting faces - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()
    print(f"Done. Saved {count} images to '{save_dir}'.")


if __name__ == "__main__":
    main()
