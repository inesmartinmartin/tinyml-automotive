# loads .npy, trains model, saves to /models

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

X_test = np.load('data/processed/X_test.npy')
X_train = np.load('data/processed/X_train.npy')
X_val = np.load('data/processed/X_val.npy')
y_test = np.load('data/processed/y_test.npy')
y_train = np.load('data/processed/y_train.npy')
y_val = np.load('data/processed/y_val.npy')

# normalization
mean = X_train.mean(axis=0)
std  = X_train.std(axis=0) + 1e-8

X_train = (X_train - mean) / std
X_val   = (X_val - mean) / std
X_test  = (X_test - mean) / std

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(513,)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(4, activation='softmax')
])

model.compile(optimizer='adam', 
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False), 
              metrics=['accuracy'])

history = model.fit(X_train, y_train, epochs=50, validation_data=(X_val, y_val))

print(model.summary())

model.save('models/model.keras')
np.save('data/processed/mean.npy', mean)
np.save('data/processed/std.npy', std)


plt.figure(figsize=(12, 4))
plt.plot(np.arange(len(history.history['accuracy'])), history.history['accuracy'], label='accuracy')
plt.plot(np.arange(len(history.history['val_accuracy'])), history.history['val_accuracy'], label='val_accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training history')
plt.legend()
plt.savefig('results/figures/training_history.png')