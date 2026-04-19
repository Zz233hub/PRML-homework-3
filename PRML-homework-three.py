import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings('ignore')

#读取数据集
df_main = pd.read_csv("LSTM-Multivariate_pollution.csv")
df_test = pd.read_csv("pollution_test_data1.csv")

#统一列名
df_main.columns = df_main.columns.str.strip().str.lower()
df_test.columns = df_test.columns.str.strip().str.lower()

#合并
df = pd.concat([df_main, df_test], ignore_index=True)

#处理日期
if 'date' in df.columns:
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    df = df.set_index('date')

#处理风向分类变量
if 'wnd_dir' in df.columns:
    df = pd.get_dummies(df, columns=['wnd_dir'], prefix='wnd_dir')

#去掉缺失值
df = df.dropna(subset=['pollution'])
df = df.fillna(df.mean())

#只保留数值列
df = df.select_dtypes(include=[np.number])

#把 pollution 放第一列，方便预测
cols = ['pollution'] + [c for c in df.columns if c != 'pollution']
df = df[cols]

print("数据加载成功！形状：", df.shape)

#构建时序数据
scaler = MinMaxScaler((0, 1))
scaled = scaler.fit_transform(df)

seq_len = 24
X, y = [], []
for i in range(seq_len, len(scaled)):
    X.append(scaled[i-seq_len:i])
    y.append(scaled[i, 0])

X = np.array(X)
y = np.array(y)

# 划分训练测试
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 转张量
X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)
y_train = torch.FloatTensor(y_train).unsqueeze(-1)
y_test = torch.FloatTensor(y_test).unsqueeze(-1)

#LSTM模型
class Model(nn.Module):
    def __init__(self, in_dim, hid_dim, n_layers):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hid_dim, n_layers, batch_first=True)
        self.fc = nn.Linear(hid_dim, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = Model(in_dim=X_train.shape[2], hid_dim=50, n_layers=2)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

#训练
epochs = 30
batch_size = 32
loader = DataLoader(TensorDataset(X_train, y_train), batch_size, shuffle=True)
losses = []

for e in range(epochs):
    model.train()
    total = 0
    for bx, by in loader:
        opt.zero_grad()
        pred = model(bx)
        loss = loss_fn(pred, by)
        loss.backward()
        opt.step()
        total += loss.item()
    avg = total / len(loader)
    losses.append(avg)
    if (e+1) % 5 == 0:
        print(f"Epoch {e+1:2d} | Loss: {avg:.4f}")

#预测 & 反归一化
model.eval()
with torch.no_grad():
    pred_train = model(X_train).numpy()
    pred_test = model(X_test).numpy()

def inv(y):
    tmp = np.zeros((len(y), df.shape[1]))
    tmp[:, 0] = y.ravel()
    return scaler.inverse_transform(tmp)[:, 0]

y_train_true = inv(y_train.numpy())
y_test_true = inv(y_test.numpy())
pred_train = inv(pred_train)
pred_test = inv(pred_test)

#指标
tr_rmse = np.sqrt(mean_squared_error(y_train_true, pred_train))
te_rmse = np.sqrt(mean_squared_error(y_test_true, pred_test))
tr_mae = mean_absolute_error(y_train_true, pred_train)
te_mae = mean_absolute_error(y_test_true, pred_test)

print("\n===== 模型评估 =====")
print(f"训练集 RMSE: {tr_rmse:.2f}")
print(f"测试集 RMSE: {te_rmse:.2f}")
print(f"训练集 MAE:  {tr_mae:.2f}")
print(f"测试集 MAE:  {te_mae:.2f}")

#画图
#损失曲线
plt.figure(figsize=(12,5))
plt.plot(losses)
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()

#预测对比曲线
plt.figure(figsize=(15,6))
plt.plot(y_test_true[:200], label='True')
plt.plot(pred_test[:200], label='Pred')
plt.title("PM2.5 Prediction")
plt.legend()
plt.show()
