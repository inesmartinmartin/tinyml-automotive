import numpy as np

X_test = np.load('data/processed/X_test.npy')
y_test = np.load('data/processed/y_test.npy')
mean = np.load('data/processed/mean.npy')
std = np.load('data/processed/std.npy')
X_test = (X_test - mean) / std

with open('data/processed/datatest_data.h', 'w') as f:
    f.write('#pragma once\n\n')
    f.write(f'const int N_SAMPLES = {len(X_test)};\n')
    f.write(f'const int N_FEATURES = 513;\n\n')
    f.write('const float test_data[178][513] = {\n')
    for row in X_test:
        f.write('  {' + ', '.join(map(str, row.tolist())) + '},\n')
    f.write('};\n\n')
    f.write('const int test_labels[178] = {')
    f.write(', '.join(map(str, y_test.astype(int).tolist())))
    f.write('};\n')