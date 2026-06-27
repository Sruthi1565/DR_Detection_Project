import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.applications import DenseNet201, MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from config import IMAGE_SIZE, NUM_CLASSES, MODELS


def create_densenet():
    base = DenseNet201(weights=None, include_top=False,
                       input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)
    out = Dense(NUM_CLASSES, activation='softmax')(x)
    return Model(inputs=base.input, outputs=out)


def create_mobilenet():
    base = MobileNetV2(weights=None, include_top=False,
                       input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)  # matched to trained model
    x = Dropout(0.3)(x)
    out = Dense(NUM_CLASSES, activation='softmax')(x)
    return Model(inputs=base.input, outputs=out)


def load_mobilenet_safe(weights_path):
    """
    Try loading MobileNetV2 as a full saved model first.
    If that fails, fall back to loading as weights only.
    """
    # Attempt 1: full saved model (.h5 saved with model.save())
    try:
        model = tf.keras.models.load_model(weights_path)
        print("MobileNetV2 loaded as full saved model.")
        return model
    except Exception as e1:
        print(f"Full model load failed ({e1}), trying weights-only...")

    # Attempt 2: weights only (model.save_weights())
    try:
        model = create_mobilenet()
        model.load_weights(weights_path)
        print("MobileNetV2 loaded as weights-only.")
        return model
    except Exception as e2:
        print(f"Weights-only load also failed: {e2}")
        raise e2


def load_densenet(weights_path):
    """
    Try loading DenseNet201 as a full saved model first.
    If that fails, fall back to loading as weights only.
    """
    # Attempt 1: full saved model
    try:
        model = tf.keras.models.load_model(weights_path)
        print("DenseNet201 loaded as full saved model.")
        return model
    except Exception as e1:
        print(f"Full model load failed ({e1}), trying weights-only...")

    # Attempt 2: weights only
    try:
        model = create_densenet()
        model.load_weights(weights_path)
        print("DenseNet201 loaded as weights-only.")
        return model
    except Exception as e2:
        print(f"Weights-only load also failed: {e2}")
        raise e2


def load_all_models():
    """
    Load all models defined in config.MODELS at startup.
    Each model tries full-model load first, then weights-only.
    Models that fail to load are skipped with a warning.
    """
    loaded = {}
    for key, config in MODELS.items():
        print(f"\n--- Loading {config['name']} from {config['weights']} ---")
        try:
            if config['type'] == 'mobilenet':
                loaded[key] = load_mobilenet_safe(config['weights'])
            elif config['type'] == 'densenet':
                loaded[key] = load_densenet(config['weights'])
            else:
                raise ValueError(f"Unknown model type: {config['type']}")
            print(f"✅ {config['name']} loaded successfully.")
        except Exception as e:
            print(f"❌ WARNING: Could not load {config['name']}: {e}")
            print(f"   '{key}' will not be available for predictions.")

    print(f"\nModels ready: {list(loaded.keys())}")
    return loaded