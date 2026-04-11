import tensorflow as tf
import numpy as np
import os

def evaluate_tflite(model_bytes, X_test, y_test):
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    input_details  = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    scale     = input_details['quantization'][0]
    zero_point = input_details['quantization'][1]

    correct = 0
    for i in range(len(X_test)):
        sample = X_test[i:i+1].astype(np.float32)

        # quantize if model expects int8
        if input_details['dtype'] == np.int8:
            sample = (sample / scale + zero_point).astype(np.int8)

        interpreter.set_tensor(input_details['index'], sample)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details['index'])

        if np.argmax(output) == y_test[i]:
            correct += 1

    return correct / len(X_test)

def representative_dataset(X_train):
    def generator():
        for i in range(500):
            yield [X_train[i:i+1].astype(np.float32)]
    return generator

if __name__ == '__main__':
    os.makedirs('models', exist_ok=True)

    # load and normalize
    mean    = np.load('data/processed/mean.npy')
    std     = np.load('data/processed/std.npy')
    X_train = (np.load('data/processed/X_train.npy') - mean) / std
    X_test  = (np.load('data/processed/X_test.npy')  - mean) / std
    y_test  = np.load('data/processed/y_test.npy')

    model = tf.keras.models.load_model('models/model.keras')

    # float conversion
    converter    = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_float = converter.convert()
    with open('models/model_float.tflite', 'wb') as f:
        f.write(tflite_float)
    float_acc  = evaluate_tflite(tflite_float, X_test, y_test)
    float_size = os.path.getsize('models/model_float.tflite') / 1024
    print(f"Float  — accuracy: {float_acc:.4f}, size: {float_size:.1f} KB")

    # INT8 conversion
    converter2 = tf.lite.TFLiteConverter.from_keras_model(model)
    converter2.optimizations = [tf.lite.Optimize.DEFAULT]
    converter2.representative_dataset = representative_dataset(X_train)
    converter2.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter2.inference_input_type = tf.int8
    converter2.inference_output_type = tf.int8
    tflite_int8 = converter2.convert()
    with open('models/model_int8.tflite', 'wb') as f:
        f.write(tflite_int8)
    int8_acc  = evaluate_tflite(tflite_int8, X_test, y_test)
    int8_size = os.path.getsize('models/model_int8.tflite') / 1024
    print(f"INT8   — accuracy: {int8_acc:.4f},  size: {int8_size:.1f} KB")
