import tensorflow as tf
import tensorflow as keras

import numpy as np

from keras.utils import load_img

from keras.applications.xception import Xception
from keras.applications.xception import preprocess_input
from keras.applications.xception import decode_predictions

from keras.preprocessing.image import ImageDataGenerator

# loading an image from disk

## constructing the path to the image 
path = './clothing-dataset-small/train/t-shirt'
image_name = '5f0a3fa0-6a3d-4b68-b213-72766a643de7.jpg'
full_name = f'{path}/{image_name}'
img = load_img(full_name, target_size=(299,299))

## converting image to an array 
x = np.array(img)


# applying transfer learning to Xception model

train_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

## reding the images from the training data
train_ds = train_gen.flow_from_directory(
    './clothing-dataset-small/train',
    target_size=(150, 150),
    batch_size=32
)


val_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

## reding the images from the validation data
val_ds = val_gen.flow_from_directory(
    './clothing-dataset-small/validation',
    target_size=(150, 150),
    batch_size=32,
    shuffle=False
)

## getting the vector presentation of the image from convolutional layers without getting into dense layer 
base_model = Xception(
    weights='imagenet',
    include_top=False,
    input_shape=(150, 150, 3)
)

base_model.trainable = False

## creating the top layer from scratch (dense layer)
inputs = keras.Input(shape=(150, 150, 3))
base = base_model(inputs, training=False)

## pooling a three-dimensional thing into a one-dimensional 
vectors = keras.layers.GlobalAveragePooling2D()(base)
outputs = keras.layers.Dense(10)(vectors)

model = keras.Model(inputs, outputs)

outputs = keras.layers.Dense(10)(vectors)

# enhancing the model
## using the optimizer to get best weight values
learning_rate = 0.01
optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

## using the loss so the optimizer knows best value to choose  
loss = keras.losses.CategoricalCrossentropy(from_logits=True)

## compiling the model 
model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])

# training the model 
history = model.fit(train_ds, epochs=10, validation_data=val_ds)