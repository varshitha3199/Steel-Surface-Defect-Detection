import os
keras_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".keras_home")
os.makedirs(keras_dir, exist_ok=True)
os.environ["KERAS_HOME"] = keras_dir

