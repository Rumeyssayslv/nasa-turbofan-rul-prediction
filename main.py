import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, confusion_matrix

from src.dataset import load_and_preprocess_data, RULWindowDataset, FEATURE_SENSORS
from src.model import CNNLSTMRegressor, NASALoss

# Hiperparametreler
WINDOW_SIZE = 30
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
NUM_EPOCHS = 50
WEIGHT_DECAY = 1e-4
BEST_MODEL_PATH = "models/best_rul_model.pth"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def main():
    print(f"Çalışma Cihazı: {device}")
    
    # 1. Veriyi Yükle ve Ön İşle
    df_train_clean, df_test_clean = load_and_preprocess_data()
    
    # Train / Val Bölünmesi (%85 Train, %15 Val)
    all_train_engines = df_train_clean['engine_id'].unique()
    np.random.seed(42)
    val_engine_ids = np.random.choice(all_train_engines, size=int(len(all_train_engines) * 0.15), replace=False)
    train_engine_ids = np.setdiff1d(all_train_engines, val_engine_ids)

    df_tr = df_train_clean[df_train_clean['engine_id'].isin(train_engine_ids)].copy()
    df_val = df_train_clean[df_train_clean['engine_id'].isin(val_engine_ids)].copy()

    # Datasets & Loaders
    train_dataset = RULWindowDataset(df_tr, FEATURE_SENSORS, window_size=WINDOW_SIZE)
    val_dataset = RULWindowDataset(df_val, FEATURE_SENSORS, window_size=WINDOW_SIZE)
    test_dataset = RULWindowDataset(df_test_clean, FEATURE_SENSORS, window_size=WINDOW_SIZE, last_cycle_only=True)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 2. Modeli Başlat
    model = CNNLSTMRegressor(n_features=len(FEATURE_SENSORS), window_size=WINDOW_SIZE).to(device)
    criterion = NASALoss(alpha_late=1.5, alpha_early=1.0)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=4, factor=0.5)

    # 3. Eğitim Döngüsü
    best_val_loss = float('inf')
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        running_train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_train_loss += loss.item() * batch_x.size(0)

        avg_train_loss = running_train_loss / len(train_dataset)

        # Doğrulama
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                preds = model(batch_x)
                running_val_loss += criterion(preds, batch_y).item() * batch_x.size(0)

        avg_val_loss = running_val_loss / len(val_dataset)
        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), BEST_MODEL_PATH)

        if epoch % 5 == 0 or epoch == NUM_EPOCHS:
            print(f"Epoch {epoch:>2}/{NUM_EPOCHS} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    # 4. Test ve Değerlendirme
    model.load_state_dict(torch.load(BEST_MODEL_PATH))
    model.eval()

    test_preds, test_actuals = [], []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            preds = model(batch_x)
            test_preds.extend(preds.cpu().numpy())
            test_actuals.extend(batch_y.numpy())

    test_preds = np.array(test_preds)
    test_actuals = np.array(test_actuals)

    # Metrikler
    rmse = np.sqrt(mean_squared_error(test_actuals, test_preds))
    mae = mean_absolute_error(test_actuals, test_preds)
    r2 = r2_score(test_actuals, test_preds)

    print("\n" + "=" * 50)
    print(" TEST EVALUATION RESULTS")
    print("=" * 50)
    print(f" RMSE: {rmse:.4f}")
    print(f" MAE:  {mae:.4f}")
    print(f" R²:   {r2:.4f}")

if __name__ == '__main__':
    main()