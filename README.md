[README.md](https://github.com/user-attachments/files/28847640/README.md)
# Face Recognition with TensorFlow

A face recognition system built with Python and TensorFlow. It collects
face images from a webcam, trains a Convolutional Neural Network (CNN) to
tell different people apart, and then recognizes faces live from the camera.

This continues my earlier computer-vision work (face blur, motion detection)
and adds a trained deep-learning model on top.

## How it works

1. **Detect** where a face is in the camera frame (OpenCV Haar cascade).
2. **Collect** many cropped face images per person into `dataset/<name>/`.
3. **Train** a CNN (TensorFlow/Keras) to classify which person a face belongs to.
4. **Recognize** faces live, showing the predicted name and a confidence score.
   Low-confidence faces are labelled "Unknown".

## Project files

- `1_collect_faces.py` - capture face images from the webcam for one person
- `2_train_model.py` - train the CNN and save `face_model.keras` + `labels.txt`
- `3_recognize.py` - run live recognition using the trained model
- `dataset/` - one subfolder per person, created automatically

## Setup

Requires Python 3.9+ and a webcam.

```bash
pip install tensorflow opencv-python numpy
```

## Usage

**Step 1 - collect images** (run once per person; do at least 2 people):

```bash
python 1_collect_faces.py
```

Enter a name when asked, look at the camera, and slowly turn your head so
it captures different angles. Repeat for each person.

**Step 2 - train the model:**

```bash
python 2_train_model.py
```

This prints the training accuracy and saves the trained model.

**Step 3 - recognize live:**

```bash
python 3_recognize.py
```

Point the camera at a face; the predicted name and confidence appear on screen.
Press `q` to quit.

## Notes / possible improvements

- More images per person and varied lighting improve accuracy.
- For a small dataset, transfer learning (e.g. MobileNetV2) would work better
  than training a CNN from scratch.
- Confidence threshold in `3_recognize.py` can be tuned for stricter "Unknown"
  handling.
