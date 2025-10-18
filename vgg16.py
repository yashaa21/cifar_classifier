from tensorflow.keras import Model, Input
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, BatchNormalization, Activation, Dropout
from tensorflow.keras.optimizers import Adam

def build_vgg16():
    inputs = Input(shape=(32, 32, 3))

    # Block 1
    x = Conv2D(64, (3,3), padding='same')(inputs)
    x = Activation('relu')(x)
    x = Conv2D(64, (3,3), padding='same')(x)
    x = Activation('relu')(x)
    x = MaxPooling2D((2,2), strides=(2,2))(x)

    # Block 2
    x = Conv2D(128, (3,3), padding='same')(x)
    x = Activation('relu')(x)
    x = Conv2D(128, (3,3), padding='same')(x)
    x = Activation('relu')(x)
    x = MaxPooling2D((2,2), strides=(2,2))(x)

    # Block 3
    x = Conv2D(256, (3,3), padding='same')(x)
    x = Activation('relu')(x)
    x = Conv2D(256, (3,3), padding='same')(x)
    x = Activation('relu')(x)
    x = Conv2D(256, (3,3), padding='same')(x)
    x = Activation('relu')(x)
    x = MaxPooling2D((2,2), strides=(2,2))(x)

    # Block 4
    x = Conv2D(512, (3,3), padding='same')(x)
    x = Activation('relu')(x)
    x = Conv2D(512, (3,3), padding='same')(x)
    x = Activation('relu')(x)
    x = Conv2D(512, (3,3), padding='same')(x)
    x = Activation('relu')(x)
    x = MaxPooling2D((2,2), strides=(2,2))(x)

    # Block 5
    x = Conv2D(512, (3,3), padding='same')(x)
    x = Activation('relu')(x)
    x = Conv2D(512, (3,3), padding='same')(x)
    x = Activation('relu')(x)
    x = Conv2D(512, (3,3), padding='same')(x)
    x = Activation('relu')(x)
    x = MaxPooling2D((2,2), strides=(2,2))(x)

    # Fully Connected Layers
    x = Flatten()(x)
    x = Dense(4096, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(4096, activation='relu')(x)
    x = Dropout(0.5)(x)
    outputs = Dense(10, activation='softmax')(x)

    # Build model
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=Adam(learning_rate=0.0008),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    return model