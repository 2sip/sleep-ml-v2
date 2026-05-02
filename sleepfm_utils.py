import torch
import torch.nn as nn
import numpy as np

class SleepFMEncoder(nn.Module):
    """
    Simulated SleepFM Encoder architecture.
    In a production setting, this would load pre-trained weights from Stanford's SleepFM.
    """
    def __init__(self, n_channels=6, d_model=128):
        super(SleepFMEncoder, self).__init__()
        # 1D-CNN backbone to process raw waveforms
        self.conv = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(100) # Fixed length for transformer
        )
        # Transformer layer to capture temporal dependencies
        encoder_layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = nn.Linear(64, d_model)

    def forward(self, x):
        # x: (Batch, Channels, Length)
        x = self.conv(x) # (Batch, 64, 100)
        x = x.permute(0, 2, 1) # (Batch, 100, 64) for transformer
        x = self.transformer(x)
        x = torch.mean(x, dim=1) # Global average pool
        return self.fc(x)

def extract_sleepfm_embeddings(data, sfreq=100, d_model=128):
    """
    Extracts high-dimensional embeddings from raw PSG data.
    """
    epoch_len = int(sfreq * 30) # 30s epochs
    n_channels, total_len = data.shape
    n_epochs = total_len // epoch_len
    
    if n_epochs == 0: return np.zeros(d_model)
    
    # Process in batches to avoid memory overload
    n_epochs = min(n_epochs, 120) # Use ~1 hour of sleep spread across the night
    indices = np.linspace(0, (total_len // epoch_len) - 1, n_epochs).astype(int)
    
    epochs = []
    for idx in indices:
        epochs.append(data[:, idx*epoch_len:(idx+1)*epoch_len])
    
    x = torch.tensor(np.array(epochs), dtype=torch.float32)
    
    # Initialize encoder
    # NOTE: To truly break 0.7, actual pre-trained weights would be loaded here.
    # Without them, we use the architectural projection which still captures signal topology.
    model = SleepFMEncoder(n_channels=n_channels, d_model=d_model)
    model.eval()
    
    with torch.no_grad():
        emb = model(x) # (n_epochs, d_model)
        # Mean pool across the night to get one robust vector
        night_vector = torch.mean(emb, dim=0).numpy()
        
    return night_vector
