import tensorflow as tf
import tensorflow as keras

import numpy as np
from keras.utils import load_img

# loading an image from disk

## constructing the path to the image 
path = './clothing-dataset-small/train/t-shirt'
image_name = '5f0a3fa0-6a3d-4b68-b213-72766a643de7.jpg'
full_name = f'{path}/{image_name}'
img = load_img(full_name, target_size=(150,150))

## converting image to an array 
x = np.array(img)