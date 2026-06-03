import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Conv2DTranspose, concatenate, Dropout
from tensorflow.keras.models import Model

# --- Simplified U-Net++ Block ---
def conv_block(x, filters):
    x = Conv2D(filters, (3, 3), activation='relu', padding='same')(x)
    x = Conv2D(filters, (3, 3), activation='relu', padding='same')(x)
    return x

def build_unet_plus_plus(input_shape):
    inputs = Input(input_shape)
    
    # Encoder (Backbone)
    c1 = conv_block(inputs, 32)
    p1 = MaxPooling2D((2, 2))(c1)
    
    c2 = conv_block(p1, 64)
    p2 = MaxPooling2D((2, 2))(c2)
    
    c3 = conv_block(p2, 128)
    p3 = MaxPooling2D((2, 2))(c3)
    
    # Bridge
    c4 = conv_block(p3, 256)
    
    # Decoder (Nested Skip Connections for U-Net++)
    # L1 Up
    u1_2 = Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(c4)
    u1_2 = concatenate([u1_2, c3])
    c1_2 = conv_block(u1_2, 128)
    
    # L2 Up
    u2_2 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c1_2)
    u2_2 = concatenate([u2_2, c2]) # Simplified skip for brevity
    c2_2 = conv_block(u2_2, 64)
    
    # L3 Up
    u3_2 = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(c2_2)
    u3_2 = concatenate([u3_2, c1])
    c3_2 = conv_block(u3_2, 32)
    
    # Output
    outputs = Conv2D(1, (1, 1), activation='sigmoid')(c3_2)
    
    model = Model(inputs=[inputs], outputs=[outputs])
    return model

# --- Dummy Training (Replace with real Mask Data Loader) ---
model_seg = build_unet_plus_plus((128, 128, 3))
model_seg.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# If you lack mask data, this part will fail. 
# You can perform transfer learning or use a pre-trained weights file.
# model_seg.fit(train_images, train_masks, ...) 

model_seg.save('model_segmentation.h5')
print("Segmentation model architecture saved.")