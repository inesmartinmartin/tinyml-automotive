# float to int8 quantization

import tensorflow as tf
import numpy as np

X_test = np.load('data/processed/X_test.npy')
y_test = np.load('data/processed/y_test.npy')

# normalization
mean = np.load('data/processed/mean.npy')
std  = np.load('data/processed/std.npy')
X_test  = (X_test - mean) / std

model = tf.keras.models.load_model('models/model.keras')

converter = tf.lite.TFLiteConverter.from_keras_model(model)

tflite_model = converter.convert() 

with open('models/model_float.tflite', 'wb') as f:
    f.write(tflite_model)


interpreter = tf.lite.Interpreter(model_content=tflite_model)
interpreter.allocate_tensors()

output_details = interpreter.get_output_details()[0]  # Model has single output.
input_details = interpreter.get_input_details()[0]  # Model has single input.
input_data = tf.constant(1., shape=[1, 513])

correct = 0

for i in range(len(X_test)):
    sample = X_test[i:i+1].astype(np.float32)  # shape [1, 513]
    
    interpreter.set_tensor(input_details['index'], sample)
    interpreter.invoke()
    
    output = interpreter.get_tensor(output_details['index'])  # shape [1, 4]
    predicted_class = np.argmax(output)
    
    if predicted_class == y_test[i]:  
        correct += 1

accuracy = correct / len(X_test)  
print(f"TFLite float accuracy: {accuracy:.4f}")

converter.optimizations = [tf.lite.Optimize.DEFAULT]


