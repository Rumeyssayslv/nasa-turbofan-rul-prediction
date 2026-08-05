import torch
import torch.nn as nn

class NASALoss(nn.Module):
    """Asimetrik NASA Loss Fonksiyonu (Geç tahmine yüksek ceza keser)."""
    def __init__(self, alpha_late=1.5, alpha_early=1.0):
        super().__init__()
        self.alpha_late = alpha_late
        self.alpha_early = alpha_early

    def forward(self, pred, target):
        diff = pred - target
        loss = torch.where(diff > 0, self.alpha_late * (diff ** 2), self.alpha_early * (diff ** 2))
        return torch.mean(loss)


class CNNLSTMRegressor(nn.Module):
    """1D CNN + LSTM Regressor Mimarisi."""
    def __init__(self, n_features, window_size=30, cnn_channels=[32, 64], kernel_size=3, lstm_hidden=64, lstm_layers=2, dropout=0.2):
        super().__init__()
        
        cnn_layers = []
        in_ch = n_features
        for out_ch in cnn_channels:
            cnn_layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            ])
            in_ch = out_ch
        self.cnn = nn.Sequential(*cnn_layers)
        
        self.lstm = nn.LSTM(
            input_size=cnn_channels[-1],
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0
        )
        
        self.regressor = nn.Sequential(
            nn.Linear(lstm_hidden, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        x = x.permute(0, 2, 1)      # (batch, n_features, window_size)
        x = self.cnn(x)              # (batch, cnn_channels[-1], window_size)
        x = x.permute(0, 2, 1)      # (batch, window_size, cnn_channels[-1])
        
        out, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]
        
        rul_pred = self.regressor(last_hidden)
        return rul_pred.squeeze(-1)