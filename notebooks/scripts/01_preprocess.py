# windowing + FFT -> saves .npy files

# docker compose exec tflm python notebooks/scripts/01_preprocess.py
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import os
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split

def get_DE_time(mat_fname): # drive end accelerometer data
    mat_contents = sio.loadmat(mat_fname) # returns dict
    keys = list(mat_contents.keys()) # ['__header__', '__version__', '__globals__', 'X097_DE_time', 'X097_FE_time', 'X097RPM']
    return mat_contents[keys[3]].flatten()

def make_windows(signal, window_size,hop_size):
    num_windows = int(signal.shape[0]/hop_size)-1
    window_mat = np.empty([num_windows, window_size])
    for i in range(num_windows):
        start = i*hop_size
        end = start + window_size
        window_mat[i] = signal[start:end]
    return window_mat

def extract_features(window):
    return np.abs(np.fft.rfft(window))

def extract_all(windows):
    return np.array([extract_features(windows[i]) for i in range(windows.shape[0])])

        




def make_subplot(signals, time, fig_name):
    fig, axes = plt.subplots(len(signals), 1, figsize=(12, 10), sharex=True,sharey=True)

    for ax, (label, signal) in zip(axes, signals.items()):
        ax.plot(time, signal[0:time.size])
        ax.set_ylabel('Acceleration (g)')
        ax.set_title(label)

    axes[-1].set_xlabel('Sample')
    plt.tight_layout()
    plt.savefig('results/figures/'+fig_name)


if __name__ == "__main__":

    os.makedirs('results/figures', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    window_size = 1024
    hop_size = 512

    # get data and show it
        
    DE_time_n = get_DE_time("data/raw/normal_0.mat")
    DE_time_bf = get_DE_time("data/raw/B007_0.mat")
    DE_time_irf = get_DE_time("data/raw/IR007_0.mat")
    DE_time_orf = get_DE_time("data/raw/OR007@6_0.mat")

    time = np.arange(1000)

    signals = {
        'Normal': DE_time_n,
        'Ball fault': DE_time_bf,
        'Inner race': DE_time_irf,
        'Outer race': DE_time_orf,
    }

    
    make_subplot(signals,np.arange(1000),'raw_signals.png')

    # make windows and show ball fault ones

    windows_n = make_windows(DE_time_n,window_size,hop_size)
    windows_bf = make_windows(DE_time_bf, window_size, hop_size)
    windows_irf = make_windows(DE_time_irf,window_size, hop_size)
    windows_orf = make_windows(DE_time_orf,window_size,hop_size)

    windows = {
        'First window': windows_bf[0,:],
        'Second window': windows_bf[1,:],
        'Third window': windows_bf[2,:]
    }

    make_subplot(windows,np.arange(window_size),'windows_bf.png')

    # extract features with fft
    feat_n = extract_all(windows_n)
    feat_bf = extract_all(windows_bf)
    feat_irf = extract_all(windows_irf)
    feat_orf = extract_all(windows_orf)

    feat_matrix = np.concatenate((feat_n,feat_bf,feat_irf,feat_orf))
    feat_class = np.concatenate(([0]*feat_n.shape[0], [1]*feat_bf.shape[0], [2]*feat_irf.shape[0], [3]*feat_orf.shape[0]))

    freq_bins = np.linspace(0, 6000, 513)  # 0 to Nyquist (12000/2) Hz

    plt.figure(figsize=(12, 4))
    plt.plot(freq_bins, np.mean(feat_n,  axis=0), label='Normal')
    plt.plot(freq_bins, np.mean(feat_irf, axis=0), label='Inner race')
    plt.plot(freq_bins, np.mean(feat_bf, axis=0), label='Ball fault')
    plt.plot(freq_bins, np.mean(feat_orf, axis=0), label='Outer race')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude')
    plt.title('Average FFT magnitude by class')
    plt.legend()
    plt.savefig('results/figures/fft_average.png')


    # shuffling and splitting data
    X,y = shuffle(feat_matrix, feat_class, random_state=42)

    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42)

    # print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    np.save('data/processed/X_train.npy', X_train)
    np.save('data/processed/X_val.npy',   X_val)
    np.save('data/processed/X_test.npy',  X_test)
    np.save('data/processed/y_train.npy', y_train)
    np.save('data/processed/y_val.npy',   y_val)
    np.save('data/processed/y_test.npy',  y_test)


