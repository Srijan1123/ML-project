import io
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

from fastapi import FastAPI, File, UploadFile, HTTPException
from pathlib import Path
from PIL import Image


# --- Initilize the FASTAPI -- 
app = FastAPI(
 title = "CIFAR-10 CNN Image Classification API",
 description = "Upload an image to classify it using a trained CNN model",
 version= '1.0'
)

# -- load the saved model -- 
BASE_DIR = Path(__file__).resolve().parent
model_path = BASE_DIR / "best_cnn_model.keras"
model = tf.keras.models.load_model(model_path)


# -- class name --- 
class_names = [
 "Airplane",
 "Automobile",
 "Bird",
 "Cat",
 "Deer",
 "Dog",
 "Frog",
 "Horse",
 "Ship",
 "Truck"
]

# --- Home route -- 
@app.get('/')
def home():
 return{
  'message': "CIFAR-10 CNN Image Classification API is running",
  "model": "Convolutional Neural Network",
  "classes": class_names
 }
 
@app.get("/model-info")
def model_info():
 return{
  "project": "CIFAR-10 Image Classification",
  "task": "Image Classification",
  "model": "CNN",
  "input_shape": "32x32x3",
  "number_of_classes": 10,
  "classes": class_names
 }
 
 
# -- Image pedictions -- 
@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
 try :
  image_bytes = await file.read()
  if not image_bytes:
   raise HTTPException(
    status_code= 400,
    detail='Uploaded image is empty'
   )
   
  if len(image_bytes) > 10 * 1024 * 1024:
   raise HTTPException(
    status_code= 413,
    detail="Image size must not exceed 10 MB"
   )
    
  # --  open image -- 
  image = Image.open(
   io.BytesIO(image_bytes)
  )

  image = image.convert('RGB')
  image = image.resize((32,32), Image.Resampling.LANCZOS)
  
  image_array = np.array(image)
  image_array = image_array.astype('float32') / 255.0
  image_array = np.expand_dims(image_array, axis = 0)
  
  #-- make predictions -- 
  predictions = model.predict(image_array, verbose = 0)
  
  # -- get predicted classs -- 
  predicted_index = int(np.argmax(predictions[0]))
  predicted_class = class_names[predicted_index]
  
  # -- get confidence -- 
  confidence = float(predictions[0][predicted_index] * 100)
  
  # Get probabilities for all classes
  probabilities = {
   class_names[i]: round(
    float(predictions[0][i] * 100),
    2
   )
   for i in range(len(class_names))
  }
  
  return{
   'message': 'Image classified sucessfully...',
   'filename': file.filename,
   'predicted_class': predicted_class,
   'confidence': round(confidence,1),
   'probabilities': probabilities
  }
  
 except HTTPException:
  raise
 except Exception:
  raise HTTPException(
   status_code=400,
   detail = "Invalid image or unable to process the uploaded file"
  )
  
 finally:
  await file.close()