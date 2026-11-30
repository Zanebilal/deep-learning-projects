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

# Build image generator for training 
train_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

## reading the images from the training data
train_ds = train_gen.flow_from_directory(
    './clothing-dataset-small/train',
    target_size=(150, 150),
    batch_size=32
)

# Build image generator for validation
val_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

## reading the images from the validation data
val_ds = val_gen.flow_from_directory(
    './clothing-dataset-small/validation',
    target_size=(150, 150),
    batch_size=32,
    shuffle=False
)


# enhancing the model
## using the optimizer to get best weight values
def make_model(learning_rate=0.01, size_inner=100):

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

    inner = keras.layers.Dense(size_inner, activation='relu')(vectors)

    outputs = keras.layers.Dense(10)(inner)

    model = keras.Model(inputs, outputs)

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

    ## using the loss so the optimizer knows best value to choose  
    loss = keras.losses.CategoricalCrossentropy(from_logits=True)

    ## compiling the model 
    model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])

    return model


## trying different inner size values to get best accuracy value
learning_rate = 0.001

scores = {}

for size in [10, 100, 1000]:
    print(size)

    model = make_model(learning_rate=learning_rate, size_inner=size)
    history = model.fit(train_ds, epochs=10, validation_data=val_ds)
    scores[size] = history.history

    print()
    print()

## plotting the results in a graph 
for size, hist in scores.items():
    plt.plot(hist['val_accuracy'], label=('val=%s' % size))

plt.xticks(np.arange(10))
plt.yticks([0.78, 0.80, 0.82, 0.825, 0.83])
plt.legend()


"""
the value of 0.01 is better in the training data but it is worst in the validation data ==> 0.01 overfits 
so best value for learning rate is 0.001 
"""

## saving the model
model.save_weights('model_v1.h5', save_format='h5')

## implementing the modelcheckpoint callback  
checkpoint = keras.callbacks.ModelCheckpoint(
    'xception_v1_{epoch:02d}_{val_accuracy:.3f}.h5',
    save_best_only=True,
    monitor='val_accuracy',
    mode='max'
) 


## training the model with a callback
learning_rate = 0.001

model = make_model(learning_rate=learning_rate)

history = model.fit(
    train_ds,
    epochs=10,
    validation_data=val_ds,
    callbacks=[checkpoint]
)