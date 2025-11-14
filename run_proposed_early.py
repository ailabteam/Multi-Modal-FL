import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from collections import OrderedDict
import pandas as pd
import os

# --- Config ---
DATA_PATH = 'data_pamap2_federated_top8_filtered.npz' 
BATCH_SIZE = 64
LOCAL_EPOCHS = 5 
ROUNDS = 20      
LR = 0.001
SPARSITY_RATIO = 0.01 # Giữ lại top 1% (Proposed method)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LOG_FILE = 'results_early_proposed.csv'

print(f"Running Proposed Method (Top {SPARSITY_RATIO*100}%) on: {DEVICE}")

# --- Load Data (Giống hệt file baseline) ---
if not os.path.exists(DATA_PATH):
    DATA_PATH = 'preprocessing/data_pamap2_federated_top8.npz'
    if not os.path.exists(DATA_PATH):
         DATA_PATH = 'data_pamap2_federated_top8.npz'

data = np.load(DATA_PATH)
X = data['X']  
y = data['y']  
client_ids = data['client_ids'] 

num_features = X.shape[1] * X.shape[2]
X_flat = X.reshape(X.shape[0], -1)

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
    return epoch_loss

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

# --- SPARSIFICATION LOGIC (NEW) ---
def get_sparse_client_update(global_model, local_model, sparsity=SPARSITY_RATIO):
    """
    Tính toán Delta = Local - Global.
    Giữ lại top k% giá trị lớn nhất.
    Trả về mô hình 'nén' đã cộng lại vào Global (để server aggregate).
    """
    global_dict = global_model.state_dict()
    local_dict = local_model.state_dict()
    
    # 1. Tính Delta (Update)
    delta_w = {}
    for k in global_dict.keys():
        delta_w[k] = local_dict[k] - global_dict[k]
        
    # 2. Tìm ngưỡng TopK trên toàn bộ mạng (Global Thresholding)
    # Flatten toàn bộ tham số thành 1 vector dài
    all_params = torch.cat([v.flatten() for v in delta_w.values()])
    num_params = all_params.numel()
    k = int(num_params * sparsity)
    if k < 1: k = 1
    
    # Tìm giá trị ngưỡng
    top_values, _ = torch.topk(torch.abs(all_params), k)
    threshold = top_values[-1]
    
    # 3. Áp dụng mask
    sparse_delta = OrderedDict()
    for k, v in delta_w.items():
        mask = torch.abs(v) >= threshold
        sparse_delta[k] = v * mask
        
    # 4. Tái tạo lại Local Weights (Simulate server receiving sparse update and applying it)
    # New_Local = Global + Sparse_Delta
    reconstructed_local = OrderedDict()
    for k in global_dict.keys():
        reconstructed_local[k] = global_dict[k] + sparse_delta[k]
        
    return reconstructed_local

def average_weights(w_list, weights):
    avg_w = OrderedDict()
    for k in w_list[0].keys():
        avg_w[k] = torch.stack([w[k].float() * weights[i] for i, w in enumerate(w_list)], 0).sum(0)
    return avg_w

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

# --- Test Split ---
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

print("STARTING PROPOSED (TOP-K) TRAINING...")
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
        
        # --- ĐIỂM KHÁC BIỆT: NÉN TRƯỚC KHI GỬI ---
        # Thay vì gửi local_model.state_dict(), ta gửi phiên bản đã nén
        compressed_weights = get_sparse_client_update(global_model, local_model, sparsity=SPARSITY_RATIO)
        
        local_weights.append(compressed_weights)
        local_sizes.append(len(Xc))
        local_losses.append(loss)

    # Aggregation
    total_size = sum(local_sizes)
    weights = [size / total_size for size in local_sizes]
    avg_weights = average_weights(local_weights, weights)

    global_model.load_state_dict(avg_weights)
    global_weights = global_model.state_dict()

    # Evaluate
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
