import pandas as pd 
from sklearn.preprocessing import StandardScaler
import torch


x_scaler = StandardScaler()
y_scaler = StandardScaler()

df = pd.read_csv(r"C:\Users\Lenovo\Desktop\ML\DataSets\evler_200.csv")

print(df.describe())

device = torch.device("cpu")
x = df[["m2","oda","yas","uzaklik","kira"]]
y = df[["fiyat"]]

x_scaled = torch.tensor(x_scaler.fit_transform(x.values),dtype=torch.float32)
y_scaled = torch.tensor(y_scaler.fit_transform(y.values),dtype=torch.float32)

model = torch.nn.Linear(5,1).to(device)
optimizer = torch.optim.SGD(model.parameters(),lr=0.00001)
loss_fn = torch.nn.MSELoss()

for epoch in range(1000):
    optimizer.zero_grad()
    y_pred = model(x_scaled)
    loss = loss_fn(y_pred,y_scaled)
    loss.backward()
    optimizer.step()

x_new = torch.tensor([[199,4,19,7.05,5289]],dtype=torch.float32).to(device)
x_new_scaled = torch.tensor(x_scaler.transform(x_new),dtype=torch.float32).to(device)
pred = model(x_new_scaled)

pred = pred.cpu().detach().numpy()
pred = y_scaler.inverse_transform(pred)
print(pred)
