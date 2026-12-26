"""Grad-CAM : contributions spatiales de la dernière carte convolutionnelle."""
from io import BytesIO
import base64
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from matplotlib import colormaps

def construire_gradcam(model):
    return keras.Model(model.inputs, [model.get_layer("gradcam_features").output, model.output])

def prediction_gradcam(grad_model, image):
    entree = tf.convert_to_tensor(image[None,...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(entree)
        features, predictions = grad_model(entree, training=False)
        classe = tf.argmax(predictions[0])
        score = predictions[0, classe]
    gradients = tape.gradient(score, features)
    if gradients is None:
        raise RuntimeError("Grad-CAM indisponible : gradients absents.")
    poids = tf.reduce_mean(gradients, axis=(1,2))
    cam = tf.reduce_sum(features[0] * poids[0], axis=-1)
    cam = tf.maximum(cam, 0)
    cam = cam / tf.maximum(tf.reduce_max(cam), 1e-8)
    carte = Image.fromarray(np.uint8(cam.numpy()*255)).resize((image.shape[1],image.shape[0]),Image.Resampling.BILINEAR)
    heat = colormaps["jet"](np.asarray(carte,dtype=np.float32)/255.)[...,:3]
    masque = (np.asarray(carte,dtype=np.float32)/255.)[...,None]
    superposition = np.clip(image*(1-.5*masque) + heat*.5*masque,0,1)
    buffer = BytesIO()
    Image.fromarray(np.uint8(superposition*255)).save(buffer,format="PNG")
    return predictions.numpy()[0],base64.b64encode(buffer.getvalue()).decode("ascii")
