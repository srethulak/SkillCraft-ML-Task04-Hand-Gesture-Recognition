import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical


dataset_path = "leapGestRecog"

images = []
labels = []


for person in os.listdir(dataset_path):

    person_path = os.path.join(dataset_path, person)

    if os.path.isdir(person_path):

        for gesture in os.listdir(person_path):

            gesture_path = os.path.join(person_path, gesture)

            if os.path.isdir(gesture_path):

                for image in os.listdir(gesture_path):

                    image_path = os.path.join(gesture_path, image)

                    img = cv2.imread(image_path)

                    img = cv2.resize(img, (64,64))

                    images.append(img)

                    labels.append(gesture)

images = np.array(images,dtype="float32")/255.0
labels = np.array(labels)

print("Images Shape:",images.shape)


encoder = LabelEncoder()
labels = encoder.fit_transform(labels)
labels = to_categorical(labels)


X_train,X_test,Y_train,Y_test = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42
)


model = Sequential()

model.add(Conv2D(32,(3,3),activation='relu',input_shape=(64,64,3)))
model.add(MaxPooling2D((2,2)))

model.add(Conv2D(64,(3,3),activation='relu'))
model.add(MaxPooling2D((2,2)))

model.add(Conv2D(128,(3,3),activation='relu'))
model.add(MaxPooling2D((2,2)))

model.add(Flatten())

model.add(Dense(128,activation='relu'))
model.add(Dropout(0.5))

model.add(Dense(labels.shape[1],activation='softmax'))

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    X_train,
    Y_train,
    epochs=10,
    batch_size=32,
    validation_data=(X_test,Y_test)
)

loss,accuracy=model.evaluate(X_test,Y_test)

print("Test Accuracy:",accuracy)

model.save("hand_gesture_model.h5")


plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train","Validation"])
plt.show()


plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Train","Validation"])
plt.show()