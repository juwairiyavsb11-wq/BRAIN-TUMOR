import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, LSTM, Bidirectional, Reshape, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# --- Configuration ---
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20
TRAIN_DIR = 'Training' # Path to your Training folder
TEST_DIR = 'Testing'   # Path to your Testing folder

# --- Data Generators ---
train_datagen = ImageDataGenerator(rescale=1./255, rotation_range=20, horizontal_flip=True)
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# --- CNN-BiLSTM Model Architecture ---
def build_cnn_bilstm(input_shape, num_classes):
    inputs = Input(shape=input_shape)
    
    # 1. CNN Layers for Feature Extraction
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = MaxPooling2D((2, 2))(x)
    
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D((2, 2))(x)
    
    x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D((2, 2))(x)
    
    # Shape at this point: (Batch, 16, 16, 128) if input is 128x128
    
    # 2. Reshape for LSTM (Time Steps, Features)
    # We treat the image height (rows) as time steps
    # New shape: (Batch, 16, 16*128) -> (Batch, 16, 2048)
    target_shape = (x.shape[1], x.shape[2] * x.shape[3])
    x = Reshape(target_shape)(x)
    
    # 3. Bi-Directional LSTM
    x = Bidirectional(LSTM(64, return_sequences=False))(x)
    x = Dropout(0.5)(x)
    
    # 4. Classification Head
    x = Dense(64, activation='relu')(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs, outputs)
    return model

# --- Build and Train ---
model = build_cnn_bilstm((IMG_SIZE, IMG_SIZE, 3), 4) # 4 classes
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=test_generator
)

# --- Save Model ---
model.save('model_classification.h5')
print("Classification model saved as 'model_classification.h5'")