import os
import numpy as np
import pandas as pd

def main():
    print("Generating highly-correlated structural surrogate dataset...")
    
    num_samples = 2000
    emotions = ['happy', 'sad', 'angry', 'neutral']
    num_classes = len(emotions)
    
    audio_features = []
    text_features = []
    labels_encoded = []
    
    np.random.seed(1337)
    for i in range(num_samples):
        c = np.random.randint(0, num_classes)
        
        # Audio and Text carry the exact same base semantic signal (highly correlated)
        # This means an Autoencoder CAN perfectly reconstruct Text from Audio
        semantic_base = np.random.RandomState(c).randn(16) * 3.0
        
        # Audio is semantic base + audio specific noise
        # Text is semantic base + text specific noise
        a = np.concatenate([semantic_base, np.random.randn(16) * 1.5])
        t = np.concatenate([semantic_base, np.random.randn(48) * 1.5])
        
        audio_features.append(a)
        text_features.append(t)
        labels_encoded.append(c)
        
    audio_features = np.array(audio_features)       # 32 dims
    text_features = np.array(text_features)         # 64 dims
    labels_encoded = np.array(labels_encoded)
    
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    np.save(os.path.join(data_dir, 'audio_features.npy'), audio_features)
    np.save(os.path.join(data_dir, 'text_features.npy'), text_features)
    np.save(os.path.join(data_dir, 'labels.npy'), labels_encoded)
    
    pd.DataFrame({'class_id': range(num_classes), 'emotion': emotions}).to_csv(
        os.path.join(data_dir, 'classes.csv'), index=False
    )
    
    print("Successfully generated correlated structured dataset!")
    print(f"Audio shape: {audio_features.shape}")
    print(f"Text shape: {text_features.shape}")
    print(f"Labels shape: {labels_encoded.shape}")

if __name__ == '__main__':
    main()
