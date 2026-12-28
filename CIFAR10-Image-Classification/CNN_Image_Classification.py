import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import tensorflow as tf
import keras

from tensorflow.keras.datasets import cifar10
from tensorflow.keras import layers, models
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (RandomFlip,RandomTranslation,Conv2D,MaxPool2D, Dropout,Flatten,Dense)
from tensorflow.keras.callbacks import (EarlyStopping,ReduceLROnPlateau,ModelCheckpoint)


from sklearn.metrics import (accuracy_score,classification_report,confusion_matrix)
(x_train,y_train),(x_test,y_test) = cifar10.load_data()
class_name = [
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

# --- Data set inspection --- 
print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)
print(x_train.dtype)

print("Min:", x_train.min())
print("Max:", x_train.max())

print(len(class_name))


# --- Class Distribution --- 
train_labels = y_train.flatten()
class_distribution = pd.Series(
 train_labels
).value_counts().sort_index()

class_distribution.index = class_name


print("\n ====  Class Distribution ==== ")
print(class_distribution)
plt.figure(figsize=(8,6))
sns.barplot(
 x = class_distribution.index,
 y = class_distribution.values
)

plt.title("CIFAR- 10 Class Distribution")
plt.xlabel('classes')
plt.ylabel('Number of images')
plt.xticks(rotation = 30)
plt.tight_layout()
plt.show()

# -- Display sample images -- 
plt.figure(figsize=(8,6))
for i in range(15):
 plt.subplot(3, 5, i+1)
 plt.imshow(x_train[i])
 label = y_train[i][0]
 plt.title(class_name[label])
 plt.axis('off')
plt.tight_layout()
plt.show()


# --- Data Preprocessing --- 
print("\n ====  Data Preprocessing ==== ")
x_train = x_train.astype('float32') /  255.0
x_test = x_test.astype('float32') / 255.0

# -- convert labels into 1D array -- 
y_train = y_train.flatten()
y_test = y_test.flatten()

print("Training shape:", x_train.shape)
print("'Testing shape:", x_test.shape)

print("Normalized min:", x_train.min())
print("Normalized max:", x_train.max())

# -- Let's Build a CNN model -- 
print("\n ===== Building CNN Model ==== ")
model = Sequential ([
 
 # -- Data Augmentiation -- 
 RandomFlip('horizontal', input_shape = (32,32,3)),
 RandomTranslation(height_factor = 0.1, width_factor = 0.1),

 Conv2D(32,(3,3), activation='relu', padding='same'),
 Conv2D(32,(3,3), activation= 'relu', padding='same'),
 MaxPool2D((2,2)),
 Dropout(0.25),

 Conv2D(64,(3,3), activation='relu', padding='same'),
 Conv2D(64, (3,3), activation='relu', padding='same'),
 MaxPool2D((2,2)),
 Dropout(0.30),

 Conv2D(128,(3,3), activation= 'relu', padding = 'same'),
 Conv2D(128,(3,3),activation='relu', padding='same'),
 MaxPool2D((2,2)),
 Dropout(0.40),

 # -- Fully connected layers -- 
 Flatten(),
 Dense(128, activation='relu'),
 Dropout(0.50),

 Dense(10, activation='softmax')
])

# -- compile model --
model.compile(
 optimizer = 'Adam',
 loss = 'sparse_categorical_crossentropy',
 metrics = ['accuracy']
)
model.summary()

# -- callbacks -- 
early_stop = EarlyStopping(
 monitor = 'val_loss',
 patience=3,
 restore_best_weights= True
)

reduce_lr = ReduceLROnPlateau(
 monitor='val_loss',
 factor=0.5,
 patience=3,
 min_lr = 0.0001
)

model_checkpoint = ModelCheckpoint(
 'best_cnn_model.keras',
 monitor= 'val_accuracy',
 save_best_only= True,
 mode = 'max'
)

# --- model training -- 
print("\n ==== Model Training ==== ")
history = model.fit(
 x_train,
 y_train,
 epochs = 12,
 batch_size = 64,
 validation_split = 0.1,
 callbacks = [
  early_stop,
  reduce_lr,
  model_checkpoint
 ],
 verbose = 1
)

# --- Training and validation visualization -- 
plt.figure(figsize=(10,8))
plt.subplot(1,2,1)

plt.plot(history.history['accuracy'], label = 'Training_accuarcy')
plt.plot(history.history['val_accuracy'], label ='validation Accuracy')
plt.title('Training vs Validation Accuracy')
plt.xlabel('Epoches')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label = 'Training loss')
plt.plot(history.history['val_loss'], label = 'validation loss')
plt.title('Training vs Validation Loss')
plt.xlabel('Epoches')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.savefig('training_history.png')
plt.show()


# -- Load best model -- 
best_model = tf.keras.models.load_model(
 'best_cnn_model.keras'
)

# -- model evluation -- 
print("\n ==== Model Evaluation ==== ")
test_loss, test_accuracy = best_model.evaluate(
 x_test,y_test,verbose = 1
)

print("\nTest loss:", test_loss)
print("\nTest Accuracy:", test_accuracy)



# --- Model predictions --- 
print("\n ==== Model Predictions ==== ")
y_prob = best_model.predict(x_test,verbose = 1)
y_pred = np.argmax(y_prob, axis = 1)

accuracy = accuracy_score(y_test, y_pred)
print("Final Accuracy:", accuracy)

# --- classification report -- 
print(
 classification_report(
  y_test,
  y_pred,
  target_names=class_name
 )
)

# --- Confusion Matrix --- 
cm = confusion_matrix(
 y_test,
 y_pred
)
plt.figure(figsize=(8,6))
sns.heatmap(
 cm,
 annot= True,
 cmap='Blues',
 fmt='d',
 xticklabels=class_name,
 yticklabels=class_name
)

plt.title('CNN Confusion matrix')
plt.xlabel('Predicted class')
plt.ylabel('Actual class')
plt.tight_layout()
plt.savefig('confusion matrix.png')
plt.close()


# -- Actual vs predicted images -- 
plt.figure(figsize=(10,8))
for i in range(20):
 plt.subplot(4,5,i+1)
 plt.imshow(x_test[i])
 actual = class_name[y_test[i]]
 predicted = class_name[y_pred[i]]
 color = 'green' if actual == predicted else "red"
 
 plt.title(
  f"Actual: {actual}\nPredicted: {predicted}",
  color = color
 )
 plt.axis('off')
plt.tight_layout()
plt.savefig('prediction_results.png')
plt.close()
 
# -- save the best model -- 
best_model.save(
 'cifar10_cnn_model.keras'
)

print("\n ====  Model saved Sucessfully ==== ")
print("Best model: best_cnn_model.keras")
print("Final model: cifar10_cnn_model.keras")

# -- custom image prediction --- 
print("\n ====== Custom Image Prediction ===== ")
def predict_image(image):
 image = image.astype('float32') / 255.0
 image = np.expand_dims(image, axis = 0)
 prediction = best_model.predict(image, verbose = 0)
 predicted_class = np.argmax(prediction[0])
 confidence = np.max(prediction[0]) * 100
 print("predicted class:", class_name[predicted_class])
 print("confidence:", round(float(confidence),2),'%')
 return predicted_class, confidence

predict_image(x_test[0] * 255.0)