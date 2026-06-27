import os
import cv2
import tensorflow as tf
from tf_explain.core.grad_cam import GradCAM

def generate_gradcam(model, processed_tensor, predicted_class_index, save_path):
    """
    Generates a GradCAM heatmap and saves it to save_path.
    Returns True on success, False on failure.
    """
    try:
        # Find last conv layer
        last_conv_layer = None
        for layer in reversed(model.layers):
            if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.SeparableConv2D)):
                last_conv_layer = layer
                break

        if last_conv_layer is None:
            last_conv_layer = model.get_layer('relu')

        explainer = GradCAM()
        data = (processed_tensor, None)
        grid = explainer.explain(
            data,
            model,
            class_index=predicted_class_index,
            layer_name=last_conv_layer.name
        )
        explainer.save(grid, '.', save_path)
        return True

    except Exception as e:
        print(f"GradCAM generation failed: {e}")
        return False