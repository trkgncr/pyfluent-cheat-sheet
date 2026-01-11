# -*- coding: utf-8 -*-
"""
Created on Tue Oct  7 11:09:08 2025

@author: turkay.gencer
"""
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import cm

import os
from timeit import default_timer as timer

import ansys.fluent.core as pyfluent
from ansys.fluent.core import examples

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

#####################################
# Mode Selection
# ===================================
bigData = True
solverMode = False
trainMode = True

#####################################
# Hyperparameters
# ===================================  
hidden_layers = [32,16]
batch_size = 64
learning_rate = 0.01
epochs = 5000
activation_fn = 'Sigmoid' # ReLU, LeakyReLU, Sigmoid, Tanh, Softsign
stop_criteria = 1e-5
device = 'cpu'

seed = 13
torch.manual_seed(seed)
np.random.seed(seed)

#####################################
# DOE Parameters
# =================================== 
if not bigData: 
    # No. of Design Points: 49
     coldVelArr = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
     hotVelArr = np.array([0.8, 1, 1.2, 1.4, 1.6, 1.8, 2.0])
     resArr = np.zeros((coldVelArr.shape[0], hotVelArr.shape[0]))
else:
    # No. of Design Points: 380
    coldVelArr = np.arange(start=0.1, stop=1.001, step=0.05)
    hotVelArr = np.arange(start=0.8, stop=2.001, step=0.05)
    resArr = np.zeros((coldVelArr.shape[0], hotVelArr.shape[0]))

#####################################
# PyFluent
# ===================================  
if solverMode:
    import_filename = examples.download_file(
        "elbow.cas.h5",
        "pyfluent/examples/DOE-ML-Mixing-Elbow",
        save_path=os.getcwd(),
    )
    # Launch Fluent
    solver = pyfluent.launch_fluent(
        mode = pyfluent.FluentMode.SOLVER,
        dimension = pyfluent.Dimension.THREE,
        precision = pyfluent.Precision.DOUBLE,
        processor_count = 4,
        product_version = pyfluent.FluentVersion.v252,
        ui_mode = pyfluent.UIMode.NO_GUI
    )
    # Read case file
    solver.settings.file.read_case(file_name=import_filename)
    
    # DoE run
    for idx1, coldVel in np.ndenumerate(coldVelArr):
        for idx2, hotVel in np.ndenumerate(hotVelArr):
            # Cold inlet
            cold_inlet = solver.settings.setup.boundary_conditions.velocity_inlet[
                "cold-inlet"
            ]
            cold_inlet.momentum.velocity_magnitude.value = coldVel
            
            # Hot inlet
            hot_inlet = solver.settings.setup.boundary_conditions.velocity_inlet[
                "hot-inlet"
            ]
            hot_inlet.momentum.velocity_magnitude.value = hotVel
            
            # Initialize & run
            solver.settings.solution.initialization.hybrid_initialize()
            solver.settings.solution.run_calculation.iterate(iter_count=200)
            
            # Report output
            report = solver.settings.solution.report_definitions.compute(report_defs=['avg-outlet-temp'])
            resArr[idx1][idx2] = report[0]['avg-outlet-temp'][0]
            
    # Save Fluent Outputs        
    np.savetxt('resArr.csv', resArr, delimiter=',')
    solver.exit()
    
# Read Fluent Outputs
try:
    if bigData:
        resArr = np.loadtxt('resArrBig.csv', delimiter=',')
    else:
        resArr = np.loadtxt('resArr.csv', delimiter=',')
except FileNotFoundError:
    print(f'Error: File ({resArr} not found!')
except Exception as e:
    print(f'Error: {e}')

# Plot Response Surface
XX, YY = np.meshgrid(coldVelArr, hotVelArr)
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(projection='3d')

surf = ax.plot_surface(XX, YY, resArr.T,
                       cmap=cm.viridis,
                       linewidth=0,
                       antialiased=False)

ax.set_title("Mixing Elbow Response Surface")
ax.set_xlabel("Cold Inlet Vel (m/s)")
ax.set_ylabel("Hot Inlet Vel (m/s)")
ax.set_zlabel("Outlet Temperature (K)")

fig.colorbar(surf, shrink=0.5, aspect=5, label='Outlet Temperature (K)')
plt.show()

#####################################
# Neural Network Pre-Porcess
# ===================================  
coldVelList = []
hotVelList = []
resultList = []

for idx1, coldVel in np.ndenumerate(coldVelArr):
    for idx2, hotVel in np.ndenumerate(hotVelArr):
        coldVelList.append(coldVel)
        hotVelList.append(hotVel)
        resultList.append(resArr[idx1][idx2])

# DOE Inputs/Outputs
X = np.vstack((np.array(coldVelList), np.array(hotVelList))).T
y = np.array(resultList).reshape(-1,1)

# Split Data - Training 80% | Validation 10% | Test 10%
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, 
    test_size=0.20, 
    random_state=seed
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, 
    test_size=0.50, 
    random_state=seed
)

# Normalize Inputs
scaler = StandardScaler()
scaler.fit(X_train)
X_scaled = scaler.transform(X)
X_train_scaled = scaler.transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Normalize Outputs
yscaler = StandardScaler()
yscaler.fit(y_train)
y_train_scaled = yscaler.transform(y_train)
y_val_scaled = yscaler.transform(y_val)
y_test_scaled = yscaler.transform(y_test)

# Numpy -> Tensor
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_scaled, dtype=torch.float32)
training_set = TensorDataset(X_train_tensor, y_train_tensor)
training_loader = DataLoader(training_set, batch_size=batch_size, shuffle=True)

X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val_scaled, dtype=torch.float32)
validation_set = TensorDataset(X_val_tensor, y_val_tensor)
validation_loader = DataLoader(validation_set, batch_size=batch_size, shuffle=False)

X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test_scaled, dtype=torch.float32)
test_set = TensorDataset(X_test_tensor, y_test_tensor)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

#####################################
# Neural Network Model
# ===================================  
class FlexibleNN(nn.Module):
    def __init__(self, input_size, hidden_layers, output_size):
        super(FlexibleNN, self).__init__()
        self.hidden_layers = nn.ModuleList()
        
        # Input layer
        self.hidden_layers.append(nn.Linear(input_size, hidden_layers[0]))
        
        # Hidden layers
        for i in range(1, len(hidden_layers)):
            self.hidden_layers.append(nn.Linear(hidden_layers[i-1], hidden_layers[i]))
        
        # Output layer
        self.output_layer = nn.Linear(hidden_layers[-1], output_size)
    
    def forward(self, phi):
        for layer in self.hidden_layers:
            phi = layer(phi)
            # phi = bn(phi)
            if activation_fn == 'ReLU':
                phi = F.relu(phi) # ACTIVATION FUNCTION #
            elif activation_fn == 'LeakyReLU':
                phi = F.leaky_relu(phi)
            elif activation_fn == 'Sigmoid':
                phi = F.sigmoid(phi)
            elif activation_fn == 'Tanh':
                phi = F.tanh(phi)
            elif activation_fn == 'Softsign':
                phi = F.softsign(phi)
            else:
                print('Custom activation function used')
        phi = self.output_layer(phi)
        return phi
    
model = FlexibleNN(input_size=2, hidden_layers=hidden_layers, output_size=1).to(device)
loss_fn = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Training Method
def train(dataloader, model, loss_fn, optimizer):
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        # Compute prediction error
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
    return loss.item()
        
# Evaluation Method
def test(dataloader, model, loss_fn):
    num_batches = len(dataloader)
    model.eval()
    test_loss = 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
    test_loss /= num_batches
    return test_loss

#####################################
# Neural Network Training
# ===================================    
if trainMode:
    log = {'loss': [], 'val_loss': []}
    start = timer()
    print('-'*40)
    for epoch in range(epochs):
        loss = train(training_loader, model, loss_fn, optimizer)
        vloss = test(validation_loader,model, loss_fn)
        
        log['loss'].append(loss)
        log['val_loss'].append(vloss)
            
        if (epoch+1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{epochs}]\n    Training Loss: {loss:.2e}')
            print(f'    Validation Loss: {vloss:.2e}')
            print('-'*40)
          
        if loss <stop_criteria:
            break
    end = timer()
    training_time = end - start
    print(f'\nTraining Time: {training_time:.2f}s')
    
    torch.save(model.state_dict(), "model.pth")
    print("Saved PyTorch Model State to model.pth")

    # Plot Loss
    pd.DataFrame(log).plot(figsize=(8,5))
    plt.yscale("log")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.grid(color='0.95')
    plt.legend(fontsize='large')
else:
    model.load_state_dict(torch.load("model.pth", weights_only=True))
    model.eval()
    
#####################################
# Test Model
# ===================================   
train_targets, train_predictions = [], []
test_targets, test_predictions = [], []
model.eval()
with torch.no_grad(): 
    for X, y in training_loader:
        X, y = X.to(device), y.to(device)
        train_targets.extend(y.detach().cpu().numpy())
        train_predictions.extend(model(X).detach().cpu().numpy())
        
    for X, y in test_loader:
        X, y = X.to(device), y.to(device)
        test_targets.extend(y.detach().cpu().numpy())
        test_predictions.extend(model(X).detach().cpu().numpy())

train_targets = yscaler.inverse_transform(train_targets)
train_predictions = yscaler.inverse_transform(train_predictions)
test_targets = yscaler.inverse_transform(test_targets)
test_predictions = yscaler.inverse_transform(test_predictions)
r2_train = r2_score(train_predictions, train_targets)
r2_test = r2_score(test_predictions, test_targets)
print("\n\nTrain R2: %0.4f" % (r2_score(train_predictions, train_targets)))
print("Test R2: %0.4f" % (r2_score(test_predictions, test_targets)))
  
fig = plt.figure(figsize=(12, 5))

fig.add_subplot(121)
sns.regplot(x=train_targets, y=train_predictions, color="g")
plt.title(f"Train Data (R$^2$={r2_train:.4f})", fontsize=16)
plt.xlabel("Ground Truth", fontsize=12)
plt.ylabel("Predictions", fontsize=12)

fig.add_subplot(122)
sns.regplot(x=test_targets, y=test_predictions, color="g")
plt.title(f"Test/Unseen Data (R$^2$={r2_test:.4f})", fontsize=16)
plt.xlabel("Ground Truth", fontsize=12)
plt.ylabel("Predictions", fontsize=12)

plt.tight_layout()

# Plot Response Surface
X = np.vstack((np.array(coldVelList), np.array(hotVelList))).T
y = np.array(resultList).reshape(-1,1)
X_tensor = torch.tensor(scaler.transform(X), dtype=torch.float32)
y_tensor = torch.tensor(yscaler.transform(y), dtype=torch.float32)
dataset = TensorDataset(X_tensor, y_tensor)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
model.eval()
z = []
with torch.no_grad():
    for X, y in dataloader:
        X, y = X.to(device), y.to(device)
        z.extend(model(X).detach().cpu().numpy())
z = yscaler.inverse_transform(z)

fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(projection='3d')

surf_gt = ax.plot_surface(XX, YY, resArr.T,
                       cmap=cm.viridis,
                       linewidth=0,
                       alpha=1,
                       antialiased=False,
                       label="Ground Truth")
surf_pred = ax.plot_surface(XX, YY, np.array(z).reshape(coldVelArr.shape[0], hotVelArr.shape[0]).T,
                       cmap=cm.coolwarm,
                       linewidth=0,
                       alpha=1,
                       antialiased=False,
                       label="Predicted")

ax.set_title("Ground Truth and Predicted Response Surfaces")
ax.set_xlabel("Cold Inlet Vel (m/s)")
ax.set_ylabel("Hot Inlet Vel (m/s)")
ax.set_zlabel("Outlet Temperature (K)")

plt.show()