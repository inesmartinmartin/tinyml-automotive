import numpy as np
import scipy.io as sio
import csv, os

def get_DE_time(mat_fname):
    mat_contents = sio.loadmat(mat_fname)
    # The DE_time key varies by file, this helper finds it dynamically
    for key in mat_contents.keys():
        if "DE_time" in key:
            return mat_contents[key].flatten()
    return None

def save_windows_to_csv(label, signal, window_size=1024, stride=1024):
    # stride=1024 means no overlap. Increase for more data.
    num_windows = (len(signal) - window_size) // stride
    
    # Let's only take 100 windows per class to keep it clean for now
    for i in range(min(num_windows, 100)):
        start = i * stride
        window = signal[start : start + window_size]
        
        fname = f'data/ei_upload/{label}.{i}.csv'
        with open(fname, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp', 'accX'])
            for t, val in enumerate(window):
                # Using milliseconds is often safer for EI's CSV uploader
                timestamp_ms = (t * (1/12000)) * 1000
                writer.writerow([timestamp_ms, float(val)])

os.makedirs('data/ei_upload', exist_ok=True)

classes = {
    'normal':     'data/raw/normal_0.mat',
    'ball':       'data/raw/B007_0.mat',
    'inner_race': 'data/raw/IR007_0.mat',
    'outer_race': 'data/raw/OR007@6_0.mat',
}

for label, path in classes.items():
    signal = get_DE_time(path)
    if signal is not None:
        save_windows_to_csv(label, signal)

print("Done. Upload these smaller files to Edge Impulse.")