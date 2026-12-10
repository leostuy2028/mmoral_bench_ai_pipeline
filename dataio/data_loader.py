#pandas reads the table, pil opens the x-ray
import base64
import pandas as pd
from io import BytesIO
from PIL import Image


#loads the mcq and free text questons from separate files
def load_closed(path="data/closed_ended.parquet"):
    return pd.read_parquet(path)


def load_open(path="data/open_ended.parquet"):
    return pd.read_parquet(path)


#converts the base64 text back into an x-ray
def decode_image(b64_string):
    #turn the saved text back into an image
    image_bytes = base64.b64decode(b64_string)
    image_file = BytesIO(image_bytes)
    return Image.open(image_file)
