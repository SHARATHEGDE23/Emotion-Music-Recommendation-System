import cv2
import numpy as np
from tensorflow.keras.models import load_model
import json

print("Starting program...")

# Load trained model
model = load_model('emotion_model.h5')
print("Model loaded successfully.")

# Load music data
with open('music_data.json', 'r') as file:
    music_data = json.load(file)
print("Music data loaded.")

emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Start webcam
# cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# if not cap.isOpened():
#     print("Camera not opening!")
#     exit()

# print("Camera started successfully.")

# face_cascade = cv2.CascadeClassifier(
#     cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
# )

# while True:
#     ret, frame = cap.read()
#     print("Reading frame:", ret)

#     if not ret:
#         print("Frame not received. Exiting...")
#         break

#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

#     faces = face_cascade.detectMultiScale(gray, 1.1, 4)
#     print("Faces detected:", len(faces))

#     for (x, y, w, h) in faces:
#         face = gray[y:y+h, x:x+w]
#         face = cv2.resize(face, (48, 48))
#         face = face / 255.0
#         face = np.reshape(face, (1, 48, 48, 1))

#         prediction = model.predict(face)
#         emotion_index = np.argmax(prediction)
#         emotion = emotion_labels[emotion_index]

#         songs = music_data[str(emotion_index)]

#         cv2.putText(frame, emotion, (x, y-10),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     1, (0, 255, 0), 2)

#         print("Detected Emotion:", emotion)
#         print("Recommended Songs:", songs)
#         print("Detection complete. Exiting...")
#         break
#     cv2.imshow("Emotion Music Recommendation System", frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()
# exit()
# for (x, y, w, h) in faces:
#     face = gray[y:y+h, x:x+w]
#     face = cv2.resize(face, (48, 48))
#     face = face / 255.0
#     face = np.reshape(face, (1, 48, 48, 1))

#     prediction = model.predict(face)
#     emotion_index = np.argmax(prediction)
#     emotion = emotion_labels[emotion_index]

#     songs = music_data[str(emotion_index)]

#     print("Detected Emotion:", emotion)
#     print("Recommended Songs:", songs)
#     print("Exiting program...")

#     cap.release()
#     cv2.destroyAllWindows()
#     exit()
# detected = False

# while True:
#     ret, frame = cap.read()

#     if not ret:
#         break

#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     faces = face_cascade.detectMultiScale(gray, 1.1, 4)

#     for (x, y, w, h) in faces:
#         face = gray[y:y+h, x:x+w]
#         face = cv2.resize(face, (48, 48))
#         face = face / 255.0
#         face = np.reshape(face, (1, 48, 48, 1))

#         prediction = model.predict(face)
#         emotion_index = np.argmax(prediction)
#         emotion = emotion_labels[emotion_index]

#         songs = music_data[str(emotion_index)]

#         print("Detected Emotion:", emotion)
#         print("Recommended Songs:", songs)

#         detected = True
#         break   # break for loop

#     if detected:
#         break   # break while loop
#     cap.release()
# cv2.destroyAllWindows()
# import time

# print("Get ready... detecting emotion in 3 seconds")
# time.sleep(3)   # Wait 3 seconds before detection

# ret, frame = cap.read()

# if not ret:
#     print("Camera error")
#     cap.release()
#     cv2.destroyAllWindows()
#     exit()

# gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
# faces = face_cascade.detectMultiScale(gray, 1.1, 4)

# if len(faces) == 0:
#     print("No face detected")
#     cap.release()
#     cv2.destroyAllWindows()
#     exit()

# (x, y, w, h) = faces[0]

# face = gray[y:y+h, x:x+w]
# face = cv2.resize(face, (48, 48))
# face = face / 255.0
# face = np.reshape(face, (1, 48, 48, 1))

# prediction = model.predict(face)
# emotion_index = np.argmax(prediction)
# emotion = emotion_labels[emotion_index]

# songs = music_data[str(emotion_index)]

# print("Detected Emotion:", emotion)
# print("Recommended Songs:", songs)

# cap.release()
# cv2.destroyAllWindows()
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

import time

start_time = time.time()
detected = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    current_time = time.time()

    # Show camera for 3 seconds before detecting
    if current_time - start_time < 8:
        cv2.putText(frame, "Get Ready...", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

    else:
        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (48, 48))
            face = face / 255.0
            face = np.reshape(face, (1, 48, 48, 1))

            prediction = model.predict(face)
            emotion_index = np.argmax(prediction)
            emotion = emotion_labels[emotion_index]
            songs = music_data[str(emotion_index)]

            cv2.putText(frame, emotion, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2)

            print("Detected Emotion:", emotion)
            print("Recommended Songs:", songs)

            detected = True
            break

    cv2.imshow("Emotion Detection", frame)

    if detected:
        time.sleep(2)
        break

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()