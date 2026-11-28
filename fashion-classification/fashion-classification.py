import tensorflow as tf
import tensorflow as keras

import numpy as np

from keras.utils import load_img

from keras.applications.xception import Xception
from keras.applications.xception import preprocess_input
from keras.applications.xception import decode_predictions

# loading an image from disk

## constructing the path to the image 
path = './clothing-dataset-small/train/t-shirt'
image_name = '5f0a3fa0-6a3d-4b68-b213-72766a643de7.jpg'
full_name = f'{path}/{image_name}'
img = load_img(full_name, target_size=(299,299))

## converting image to an array 
x = np.array(img)

# using the Xception model to predict the category of our image 

## creating the model 
model = Xception(weights='imagenet', input_shape=(299, 299, 3))

X = np.array([x])

## processing the image 
X = preprocess_input(X)

## prediction
pred = model.predict(X)
print(pred.shape)  ## (1,1000) -- prob of there is 1000 classes our image may belong to

## decoding the prediction -- knowing which top classes the image belongs to 
print(decode_predictions(pred))   ## top class : jersey with probability 0.6819624
