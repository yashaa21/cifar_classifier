from tensorflow.keras import Model, Input
from tensorflow.keras.layers import Conv2D, BatchNormalization, Activation, Add, GlobalAveragePooling2D, Dense
from tensorflow.keras.optimizers import Adam

def resnet_block(x, filters, downsample=False):
    stride = 2 if downsample else 1
    shortcut = x

    # First convolution
    x = Conv2D(filters, (3,3), strides=stride, padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    # Second convolution
    x = Conv2D(filters, (3,3), strides=1, padding='same')(x)
    x = BatchNormalization()(x)

    # Adjust shortcut if downsampling
    if downsample:
        shortcut = Conv2D(filters, (1,1), strides=2, padding='same')(shortcut)
        shortcut = BatchNormalization()(shortcut)

    # Add shortcut
    x = Add()([x, shortcut])
    x = Activation('relu')(x)
    return x

def build_resnet18():
    inputs = Input(shape=(32,32,3))

    # Initial convolution
    x = Conv2D(64, (3,3), strides=1, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    # Stage 1
    x = resnet_block(x, 64)
    x = resnet_block(x, 64)

    # Stage 2
    x = resnet_block(x, 128, downsample=True)
    x = resnet_block(x, 128)

    # Stage 3
    x = resnet_block(x, 256, downsample=True)
    x = resnet_block(x, 256)

    # Stage 4
    x = resnet_block(x, 512, downsample=True)
    x = resnet_block(x, 512)

    # Global pooling and output
    x = GlobalAveragePooling2D()(x)
    outputs = Dense(10, activation='softmax')(x)

    model = Model(inputs, outputs)
    optimizer = Adam(learning_rate=0.0008)
    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

    return model