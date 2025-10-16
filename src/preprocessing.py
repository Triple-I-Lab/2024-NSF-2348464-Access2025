# import numpy as np
# import librosa
# import os
# from typing import Tuple, List, Optional
# import json
# from sklearn.preprocessing import StandardScaler


# class AudioPreprocessor:
#     """Extract MFCC features from audio files - following reference code"""
    
#     def __init__(self, 
#                  n_mfcc: int = 40,
#                  sample_rate: int = 22050,
#                  duration: float = 3.0):
#         self.n_mfcc = n_mfcc
#         self.sample_rate = sample_rate
#         self.duration = duration
        
#         print(f"AudioPreprocessor initialized:")
#         print(f"  n_mfcc: {n_mfcc}")
#         print(f"  sample_rate: {sample_rate} Hz")
#         print(f"  duration: {duration}s")
    
#     def extract_features(self, file: str) -> np.ndarray:
#         """
#         Extract MFCC features - following reference method
#         Returns (40,) array
#         """
#         # Load audio
#         audio, sr = librosa.load(file, sr=self.sample_rate, duration=self.duration)
        
#         # Extract MFCCs: (40, time_frames)
#         mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=self.n_mfcc)
        
#         # Take mean across time: (40, time) -> (40,)
#         features = np.mean(mfcc.T, axis=0)
        
#         return features


# class MusicalInstrumentDataset:
#     """Load and preprocess Musical Instrument dataset"""
    
#     def __init__(self, data_dir: str = "data/musical"):
#         self.data_dir = data_dir
#         self.preprocessor = AudioPreprocessor()
        
#         # Get classes
#         self.classes = sorted([d for d in os.listdir(data_dir) 
#                               if os.path.isdir(os.path.join(data_dir, d))])
#         self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
#         print(f"Musical Instrument Dataset:")
#         print(f"  Classes: {self.classes}")
    
#     def load_dataset(self) -> Tuple[np.ndarray, np.ndarray]:
#         """Load all audio files and extract features"""
#         features_list = []
#         labels_list = []
        
#         print("\nLoading audio files...")
        
#         for class_name in self.classes:
#             class_dir = os.path.join(self.data_dir, class_name)
#             class_idx = self.class_to_idx[class_name]
            
#             audio_files = [f for f in os.listdir(class_dir) 
#                           if f.endswith(('.wav', '.mp3'))]
            
#             print(f"  {class_name}: {len(audio_files)} files")
            
#             for audio_file in audio_files:
#                 filepath = os.path.join(class_dir, audio_file)
#                 try:
#                     features = self.preprocessor.extract_features(filepath)
#                     features_list.append(features)
#                     labels_list.append(class_idx)
#                 except Exception as e:
#                     print(f"    Error: {audio_file}: {e}")
        
#         # Convert to arrays
#         X = np.array(features_list)  # (N, 40)
#         Y = np.array(labels_list)    # (N,)
        
#         print(f"\nRaw features loaded:")
#         print(f"  X shape: {X.shape}")
#         print(f"  Y shape: {Y.shape}")
#         print(f"  X range BEFORE scaling: [{X.min():.3f}, {X.max():.3f}]")
        
#         # Normalize using StandardScaler (like reference code)
#         scaler = StandardScaler()
#         X = scaler.fit_transform(X)
        
#         print(f"  X range AFTER scaling: [{X.min():.3f}, {X.max():.3f}]")
#         print(f"  X mean: {X.mean():.3f}, std: {X.std():.3f}")
        
#         # Reshape to (N, 10, 4) for CNN
#         X = X.reshape(-1, 10, 4)
        
#         print(f"  Final shape: {X.shape}")
        
#         return X, Y
    
#     def save_processed_data(self, save_dir: str = "data/processed"):
#         """Process and save dataset"""
#         os.makedirs(save_dir, exist_ok=True)
        
#         features, labels = self.load_dataset()
        
#         np.save(os.path.join(save_dir, "musical_features.npy"), features)
#         np.save(os.path.join(save_dir, "musical_labels.npy"), labels)
        
#         metadata = {
#             'classes': self.classes,
#             'class_to_idx': self.class_to_idx,
#             'n_samples': len(features)
#         }
        
#         with open(os.path.join(save_dir, "musical_metadata.json"), 'w') as f:
#             json.dump(metadata, f, indent=2)
        
#         print(f"\nSaved to: {save_dir}/")
    
#     @staticmethod
#     def load_processed_data(save_dir: str = "data/processed"):
#         """Load processed data"""
#         features = np.load(os.path.join(save_dir, "musical_features.npy"))
#         labels = np.load(os.path.join(save_dir, "musical_labels.npy"))
        
#         with open(os.path.join(save_dir, "musical_metadata.json"), 'r') as f:
#             metadata = json.load(f)
        
#         print(f"Loaded from: {save_dir}/")
#         print(f"  Features: {features.shape}")
#         print(f"  Labels: {labels.shape}")
#         print(f"  Classes: {metadata['classes']}")
        
#         return features, labels, metadata


# if __name__ == "__main__":
#     print("="*70)
#     print("PREPROCESSING - Following Reference Method")
#     print("="*70)
    
#     dataset = MusicalInstrumentDataset(data_dir="data/musical")
#     dataset.save_processed_data(save_dir="data/processed")
    
import os
import requests
import zipfile
from tqdm import tqdm
import shutil


def download_audiomnist():
    """Download audioMNIST dataset"""
    
    url = "https://github.com/soerenab/AudioMNIST/archive/master.zip"
    save_dir = "data"
    zip_path = os.path.join(save_dir, "audiomnist.zip")
    extract_dir = os.path.join(save_dir, "audiomnist_raw")
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Check if already downloaded
    if os.path.exists(extract_dir) and len(os.listdir(extract_dir)) > 0:
        print(f"AudioMNIST already exists at: {extract_dir}")
        return extract_dir
    
    print("Downloading audioMNIST dataset...")
    print(f"URL: {url}")
    
    # Download
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(zip_path, 'wb') as f:
        with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))
    
    print(f"\nDownloaded to: {zip_path}")
    
    # Extract
    print("Extracting...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(save_dir)
    
    # Move files to clean directory
    temp_dir = os.path.join(save_dir, "AudioMNIST-master", "data")
    if os.path.exists(temp_dir):
        if os.path.exists(extract_dir):
            shutil.rmtree(extract_dir)
        shutil.move(temp_dir, extract_dir)
        shutil.rmtree(os.path.join(save_dir, "AudioMNIST-master"))
    
    # Clean up
    os.remove(zip_path)
    
    print(f"Extracted to: {extract_dir}")
    print("Download complete!")
    
    return extract_dir


import numpy as np
import librosa
import os
from tqdm import tqdm
import json


def extract_features(file):
    """Extract MFCC features - same as reference code"""
    audio, sr = librosa.load(file, sr=22050)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    features = np.mean(mfcc.T, axis=0)
    return features


def preprocess_audiomnist(data_dir="data/audiomnist_raw"):
    """Process audioMNIST dataset following reference code structure"""
    
    print("Processing audioMNIST dataset...")
    print(f"Data directory: {data_dir}")
    
    dataset = []
    
    # AudioMNIST structure: data/{speaker_id}/{digit}_{speaker_id}_{index}.wav
    # 60 speakers, 10 digits (0-9), ~50 samples per digit per speaker
    
    speakers = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    
    print(f"Found {len(speakers)} speakers")
    
    for speaker in tqdm(speakers, desc="Processing speakers"):
        speaker_dir = os.path.join(data_dir, speaker)
        
        files = [f for f in os.listdir(speaker_dir) if f.endswith('.wav')]
        
        for file in files:
            filepath = os.path.join(speaker_dir, file)
            
            try:
                # Extract features
                features = extract_features(filepath)
                
                # Get label from filename: {digit}_{speaker}_{index}.wav
                digit = int(file.split('_')[0])
                
                dataset.append([features, digit])
                
            except Exception as e:
                print(f"Error processing {file}: {e}")
                continue
    
    print(f"\nTotal samples processed: {len(dataset)}")
    
    # Convert to arrays
    X = np.array([d[0] for d in dataset])  # (N, 40)
    Y = np.array([d[1] for d in dataset])  # (N,)
    
    print(f"X shape: {X.shape}")
    print(f"Y shape: {Y.shape}")
    
    # Check distribution
    unique, counts = np.unique(Y, return_counts=True)
    print("\nClass distribution:")
    for digit, count in zip(unique, counts):
        print(f"  Digit {digit}: {count} samples")
    
    # Normalize using StandardScaler (like reference)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    print(f"\nAfter normalization:")
    print(f"  X range: [{X.min():.3f}, {X.max():.3f}]")
    print(f"  X mean: {X.mean():.3f}, std: {X.std():.3f}")
    
    # Reshape to (N, 10, 4)
    X = X.reshape(-1, 10, 4)
    
    # Save processed data
    save_dir = "data/processed"
    os.makedirs(save_dir, exist_ok=True)
    
    np.save(os.path.join(save_dir, "audiomnist_features.npy"), X)
    np.save(os.path.join(save_dir, "audiomnist_labels.npy"), Y)
    
    metadata = {
        'n_samples': len(X),
        'n_classes': 10,
        'feature_shape': list(X.shape[1:]),
        'class_distribution': {int(k): int(v) for k, v in zip(unique, counts)}
    }
    
    with open(os.path.join(save_dir, "audiomnist_metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nSaved to: {save_dir}/")
    print(f"  audiomnist_features.npy: {X.shape}")
    print(f"  audiomnist_labels.npy: {Y.shape}")
    
    return X, Y, metadata


if __name__ == "__main__":
    # Download if needed
    data_dir = download_audiomnist()
    
    # Process
    preprocess_audiomnist(data_dir)
    
    print("\nDone!")