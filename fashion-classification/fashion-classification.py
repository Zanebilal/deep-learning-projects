import tensorflow as tf
import tensorflow as keras

import numpy as np

import matplotlib.pyplot as plt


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

input_size = 299

# Build image generator for training 
train_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input, 
    shear_range=10,
    zoom_range=0.1,
    horizontal_flip=True)

## reading the images from the training data
train_ds = train_gen.flow_from_directory(
    './clothing-dataset-small/train',
    target_size=(input_size, input_size),
    batch_size=32
)

# Build image generator for validation
val_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

## reading the images from the validation data
val_ds = val_gen.flow_from_directory(
    './clothing-dataset-small/validation',
    target_size=(input_size, input_size),
    batch_size=32,
    shuffle=False
)


# enhancing the model
## using the optimizer to get best weight values
def make_model(input_size = 150 , learning_rate=0.01, size_inner=100, droprate=0.5):

    ## getting the vector presentation of the image from convolutional layers without getting into dense layer 
    base_model = Xception(
    weights='imagenet',
    include_top=False,
    input_shape=(input_size, input_size , 3)
    )

    base_model.trainable = False
    
    ## creating the top layer from scratch (dense layer)
    inputs = keras.Input(shape=(input_size, input_size, 3))
    base = base_model(inputs, training=False)

    ## pooling a three-dimensional thing into a one-dimensional 
    vectors = keras.layers.GlobalAveragePooling2D()(base)

    inner = keras.layers.Dense(size_inner, activation='relu')(vectors)

    ## adding a dropout layer 
    drop = keras.layers.Dropout(droprate)(inner)

    outputs = keras.layers.Dense(10)(drop)

    model = keras.Model(inputs, outputs)

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

    ## using the loss so the optimizer knows best value to choose  
    loss = keras.losses.CategoricalCrossentropy(from_logits=True)

    ## compiling the model 
    model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])

    return model




## implementing the modelcheckpoint callback  
checkpoint = keras.callbacks.ModelCheckpoint(
    'xception_v4_1_{epoch:02d}_{val_accuracy:.3f}.h5',
    save_best_only=True,
    monitor='val_accuracy',
    mode='max'
) 


## training the model with a callback
learning_rate = 0.0005
size = 100
droprate = 0.2

model = make_model(input_size=input_size,
    learning_rate=learning_rate,
    size_inner=size,
    droprate=droprate)

history = model.fit(
    train_ds,
    epochs=50,
    validation_data=val_ds,
    callbacks=[checkpoint]
)

# testing the model in the test dataset 


# Create image generator for test data
test_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

# Path of test images directory
test_imgs_dir = './clothing-dataset-small/test'

# Load in test images to generator
test_ds = test_gen.flow_from_directory(directory=test_imgs_dir,
                                       target_size=(299,299),
                                       batch_size=32,
                                       shuffle=False)

test_img_path = './clothing-dataset-small/test/pants/c8d21106-bbdb-4e8d-83e4-bf3d14e54c16.jpg'

## loading the image 
test_img = load_img(test_img_path, target_size=(299, 299))
## converting the image into a numpy array 
x = np.array(test_img)
X = np.array([x])

## preparing the image 
X = preprocess_input(X)
pred = model.predict(X)
print(pred)