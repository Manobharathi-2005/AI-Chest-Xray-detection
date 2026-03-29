import tensorflow as tf
print(tf.__version__)          # e.g. 2.12.0
tf.keras.models.load_model("basemodel.h5", compile=False)
