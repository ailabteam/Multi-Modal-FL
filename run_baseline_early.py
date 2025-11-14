import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from collections import OrderedDict
import pandas as pd # Thêm pandas để lưu log
import os

# --- Config ---
# Lưu ý: Kiểm tra kỹ tên file data của bạn trên server
DATA_PATH = 'data_pamap2_federated_top8_filtered.npz' 
BATCH_SIZE = 64
LOCAL_EPOCHS = 5 # Giữ thống nhất là 5 như trong paper
ROUNDS = 20      # Chạy 20 round như trong paper (thay vì 100)
LR = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LOG_FILE = 'results_early_baseline.csv' # Tên file log

print(f"Running on: {DEVICE}")

# --- Load dữ liệu ---
if not os.path.exists(DATA_PATH):
    # Fallback nếu tên file khác (ví dụ file tạo từ bước preprocessing)
    DATA_PATH = 'preprocessing/data_pamap2_federated_top8.npz'
    if not os.path.exists(DATA_PATH):
         DATA_PATH = 'data_pamap2_federated_top8.npz'

print(f"Loading data from: {DATA_PATH}")
data = np.load(DATA_PATH)
X = data['X']  
y = data['y']  
client_ids = data['client_ids'] 

# Flatten X cho Early Fusion MLP: (N, 100, 52) -> (N, 5200)
# Lưu ý: Code cũ của bạn để input_dim=5200, nhưng data gốc có thể là 51 feature hoặc 52. 
# Hãy kiểm tra shape X thực tế. Nếu X shape là (N, 100, 51) thì input là 5100.
# Tôi sẽ dùng X.shape[1] * X.shape[2] để tự động tính.
num_features = X.shape[1] * X.shape[2]
X_flat = X.reshape(X.shape[0], -1)

print(f"Input features flattened: {num_features}")

# --- Prepare Client Data ---
clients_data = {}
for client in np.unique(client_ids):
    idxs = np.where(client_ids == client)[0]
    clients_data[client] = (X_flat[idxs], y[idxs])

# --- Helper Functions ---
def get_dataloader(X, y, batch_size=BATCH_SIZE, shuffle=True):
    tensor_x = torch.tensor(X, dtype=torch.float32)
    tensor_y = torch.tensor(y, dtype=torch.long)
    dataset = TensorDataset(tensor_x, tensor_y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def train_local(model, dataloader, epochs=LOCAL_EPOCHS):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    epoch_loss = 0
    for _ in range(epochs):
        batch_loss = []
        for batch_x, batch_y in dataloader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()
            batch_loss.append(loss.item())
        epoch_loss = sum(batch_loss)/len(batch_loss)
    return epoch_loss # Trả về loss của epoch cuối

def average_weights(w_list, weights):
    avg_w = OrderedDict()
    for k in w_list[0].keys():
        avg_w[k] = torch.stack([w[k].float() * weights[i] for i, w in enumerate(w_list)], 0).sum(0)
    return avg_w

def evaluate(model, dataloader):
    model.eval()
    correct = 0
    total = 0
    criterion = nn.CrossEntropyLoss()
    total_loss = 0
    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            total_loss += loss.item() * batch_y.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)
    return correct / total, total_loss / total

# --- MLP Model ---
class MLP(nn.Module):
    def __init__(self, input_dim, num_classes=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        return self.net(x)

# --- Test Set Split (10%) ---
np.random.seed(42)
all_indices = np.arange(len(X_flat))
np.random.shuffle(all_indices)
split_idx = int(0.9 * len(all_indices))
test_idx = all_indices[split_idx:]
X_test, y_test = X_flat[test_idx], y[test_idx]
test_loader = get_dataloader(X_test, y_test, shuffle=False)

# --- Main FL Loop ---
global_model = MLP(input_dim=num_features).to(DEVICE)
global_weights = global_model.state_dict()

results = []

print("STARTING BASELINE (STANDARD FEDAVG) TRAINING...")
for r in range(1, ROUNDS+1):
    local_weights = []
    local_sizes = []
    local_losses = []
    
    for client in clients_data.keys():
        local_model = MLP(input_dim=num_features).to(DEVICE)
        local_model.load_state_dict(global_weights)
        Xc, yc = clients_data[client]
        loader = get_dataloader(Xc, yc)
        
        # Train Local
        loss = train_local(local_model, loader, epochs=LOCAL_EPOCHS)
        
        # Trong Baseline: Client gửi TOÀN BỘ weights
        local_weights.append(local_model.state_dict())
        local_sizes.append(len(Xc))
        local_losses.append(loss)

    # Aggregation
    total_size = sum(local_sizes)
    weights = [size / total_size for size in local_sizes]
    avg_weights = average_weights(local_weights, weights)

    global_model.load_state_dict(avg_weights)
    global_weights = global_model.state_dict()

    # Evaluate Global Model
    test_acc, test_loss = evaluate(global_model, test_loader)
    avg_train_loss = sum(local_losses) / len(local_losses)
    
    print(f"Round {r}: Test Acc: {test_acc*100:.2f}%, Test Loss: {test_loss:.4f}, Train Loss: {avg_train_loss:.4f}")
    
    results.append({
        'round': r,
        'test_acc': test_acc,
        'test_loss': test_loss,
        'train_loss': avg_train_loss
    })

# Save results
df = pd.DataFrame(results)
df.to_csv(LOG_FILE, index=False)
print(f"Results saved to {LOG_FILE}")
