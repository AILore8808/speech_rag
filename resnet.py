import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Sequential
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import pathlib

dataset = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
directory = tf.keras.utils.get_file("flower_photos", origin=dataset, untar=True)
data_directory = pathlib.Path(directory)

# ...existing code...
print("Available class folders:", [f.name for f in data_directory.iterdir() if f.is_dir()])
# ...existing code...


img_height, img_width = 180, 180
batch_size = 32

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_directory,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size,
)
classnames = train_ds.class_names

validation_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_directory,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size,
    
)

plt.figure(figsize=(10,10))
for images, labels in train_ds.take(1):
    for i in range(6):
        ax = plt.subplot(3,3,i+1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(classnames[labels[i]])
        plt.axis("off")
        
#create resnet model

resnet_model= Sequential()
pretrained_model= tf.keras.applications.ResNet50(include_top=False,
                                                 input_shape=(img_height,img_width,3),
                                                 pooling='avg',
                                                 weights='imagenet')

for layer in pretrained_model.layers:
    layer.trainable=False
resnet_model.add(pretrained_model)

resnet_model.add(layers.Flatten())
resnet_model.add(layers.Dense(512, activation='relu'))
resnet_model.add(layers.Dense(5, activation='softmax'))

resnet_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',  # <-- change here
    metrics=['accuracy']
)
history = resnet_model.fit(train_ds, validation_data=validation_ds, epochs=18)

fig1 = plt.gcf()
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.axis(ymin=0.4, ymax=1)
plt.grid()
plt.title('Model Accuracy')
plt.ylabel
plt.xlabel('Epochs')
plt.legend(['train', 'val'])
plt.show()

#model inference

import cv2
import numpy as np
rose_dir = data_directory / "flower_photos/roses"
rose_images = list(rose_dir.glob("*.jpg"))
image_path = str(rose_images[0])  # Use the first rose image

image = cv2.imread(image_path)
image_resized = cv2.resize(image, (img_height, img_width))
image = np.expand_dims(image_resized, axis=0)
image_pred = resnet_model.predict(image)

image_output_class = classnames[np.argmax(image_pred)]
print(f'The image most likely belongs to {image_output_class} class')
