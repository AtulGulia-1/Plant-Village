import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import numpy as np
import os

print("Checking class distribution:")
dataset_path = '/Users/atulgulia/Documents/PlantVillage'  

for folder in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder)
    if os.path.isdir(folder_path):
        print(folder, len(os.listdir(folder_path)))

batch_size = 32
img_height = 128
img_width = 128

# --- Data loading ---
train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(img_height, img_width),
    batch_size=batch_size
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

class_names = train_ds.class_names
num_classes = len(class_names)
print('\nClasses:', class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(2000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# --- Data Augmentation ---
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.5),
    layers.RandomZoom(0.4),
    layers.RandomContrast(0.4),
    layers.RandomBrightness(0.4),
])

# --- Transfer learning base model ---
base_model = tf.keras.applications.MobileNetV2(input_shape=(img_height, img_width, 3),
                                               include_top=False, weights='imagenet')
base_model.trainable = False

model = models.Sequential([
    data_augmentation,
    layers.Rescaling(1./255, input_shape=(img_height, img_width, 3)),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00005),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# --- Training with callbacks ---
early_stop = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
model_ckpt = ModelCheckpoint('best_model.keras', monitor='val_loss', save_best_only=True)

print("Initial transfer learning feature training...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=40,  
    callbacks=[early_stop, model_ckpt]
)

# --- Fine-tune pretrained model ---
print("Fine-tuning MobileNetV2 (unfreeze base)...")
base_model.trainable = True
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
history_ft = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20, 
    callbacks=[early_stop, model_ckpt]
)

total_acc = history.history["accuracy"] + history_ft.history["accuracy"]
total_val_acc = history.history["val_accuracy"] + history_ft.history["val_accuracy"]
total_loss = history.history["loss"] + history_ft.history["loss"]
total_val_loss = history.history["val_loss"] + history_ft.history["val_loss"]

print(f"\nTotal epochs completed: {len(total_acc)} (should be up to 60)")

# --- Training curves ---
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(total_acc, label='Train Accuracy')
plt.plot(total_val_acc, label='Val Accuracy')
plt.legend()
plt.title("Model Accuracy")
plt.subplot(1, 2, 2)
plt.plot(total_loss, label='Train Loss')
plt.plot(total_val_loss, label='Val Loss')
plt.legend()
plt.title("Model Loss")
plt.show()

# --- Analysis: batch prediction ---
y_true, y_pred = [], []
for images, labels in val_ds:
    preds = np.argmax(model.predict(images), axis=1)
    y_true.extend(labels.numpy())
    y_pred.extend(preds)

print("\n--- Classification Report ---")
print(classification_report(y_true, y_pred, target_names=class_names))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

# --- Single image prediction function ---
from tensorflow.keras.preprocessing import image
def predict_single_image(model, img_path):
    img = image.load_img(img_path, target_size=(img_height, img_width))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    preds = model.predict(img_array)
    predicted_class = class_names[np.argmax(preds)]
    confidence = np.max(preds)
    print(f"Image: {os.path.basename(img_path)}\nPredicted: {predicted_class} (Confidence: {confidence:.2f})")


model.save('tomato_leaf_disease_model.keras')
print("Model saved as tomato_leaf_disease_model.keras")
