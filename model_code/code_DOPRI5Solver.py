

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchdiffeq import odeint   

import matplotlib.pyplot as plt

from plotting_exports import save_plotting_data


##  Description: This is the code for a neural ODE, using dopri8 for integration and Adam as the optimizer.
## As well we use Pytorch library

torch.set_default_dtype(torch.float64) 

d = 3      # state dimension
H = 40     # hidden neurons

##################################
## Load data

print("Executting")
data_dir = "C:/Users/ajiqu/OneDrive/Documents/PSU2026/Fall2026/ML/Final_project_ml/CS545_Final_Project/model_code/data"
df = pd.read_csv(f"{data_dir}/lorenz_data_pure.csv")

t = df["t"].values
all_data = df[["x", "y", "z"]].values     #  Data and its shape (10001, 3)

## This is the step size for time. dt=0.01
dt = t[1] - t[0]           


## Given that the Lorenz system is chaotic and trajectories diverge very rapidly, 
# we train the neural network in shorter segments. Each segment will have 100 data points

starting_point, split = int(0 / dt), int(80.0 / dt)

####################################
## Divide de data set into smaller portions

def make_windows(all_data, start, stop, M=101, step_v=100):

    idx = np.arange(start, stop - M + 1, step_v) ## [ 500  600  700  800  900 1000 ... 7800]

    windows = []

    for i in idx:
        window = all_data[i:i + M]
        windows.append(window)

    windows = np.array(windows)

    return windows, idx


#####################################################
## Split the data into a training set and a test set

Xtr, idx_tr = make_windows(all_data, starting_point, split)  # Training data, shape (79, 101, 3) 
## The training data consists of 79 partitions, each containing 101 data points for three variables x, y, z

## Test data. We will use this at the end of the algorithm
Xte, idx_te = make_windows(all_data, split, len(all_data))  # For the test data, shape (20, 101, 3)


##################################################################
### Normalization process
##
## Calculate the global mean and standard deviation

mu = Xtr.reshape(-1, d).mean(axis=0)
sd = Xtr.reshape(-1, d).std(axis=0)

def normalize(x):  

    return (x - mu) / sd


def denormalize(z): 

    return z * sd + mu

## These are the target values; they will be used in the loss function.
## Normalize the target values
Y = torch.tensor(normalize(Xtr)).transpose(0, 1)   # (101, 79, 3) 

M, n, _ = Y.shape
L = M - 1    # 100 steps per window
h = dt      # step size 0.01


## Define parameters for the neural ODE

W1 = torch.empty(H, d).uniform_(-0.5, 0.5).requires_grad_() ## creates an uninitialized (40, 3) tensor.
                                                            ## fills it in place with random values from U(-0.5, 0.5).
                                                            ## turns on gradient tracking for backpropagation

b1 = torch.empty(H).uniform_(-0.5, 0.5).requires_grad_()

W2 = torch.empty(d, H).uniform_(-0.5, 0.5).requires_grad_()

b2 = torch.empty(d).uniform_(-0.5, 0.5).requires_grad_()

## Neural network,  model: 3 -> 40 (sigmoid) -> 3
def f(t, z):
    u = torch.sigmoid(z @ W1.T + b1)
    return u @ W2.T + b2


## The initial states are learned too
x0 = Y[0].clone().requires_grad_() ## Make a copy and turns on gradient tracking
                                    ## Adam will update x0 in place ## shape (79,3)


#print("This is z0", x0.shape)


RTOL = 1e-5 ## relative tolerance
ATOL = 1e-6  ## absolute tolerance

METHOD = "dopri5" ## The ODE solver
#METHOD = "dopri8"

def forward(f, z0, n_steps=L):  ##  The function that gives the slopes (neural ODE), initial state, 
                                ##number of time steps to integrate

    t_eval = torch.arange(n_steps + 1, dtype=z0.dtype) * h  ## # output times 0, 0.01, ..., 1.0


    Z = odeint(f, z0, t_eval, method=METHOD, rtol=RTOL, atol=ATOL) ## shape (101, 79, 3)

    return Z ## The predicted trajectory for the neural ODE



################################
### Loss function
## Predicted trajectory minus target values
def data_loss(Z, Y_target):

    return ((Z - Y_target) ** 2).sum() / (Z.shape[0] * Z.shape[1])  ##Z.shape[0] = 101 , Z.shape[1]=79


# The weight-decay term ## L2 regularization

def weight_penalty():
    return (W1 ** 2).sum() + (W2 ** 2).sum()


# Here we define the total loss function

def loss_fn(wd=1e-5): ## weight decay parameter

    Z = forward(f, x0, L) ## Forward pass

    loss_val = data_loss(Z, Y[:L + 1]) 

    
    return loss_val + wd * weight_penalty()


### Here we defined the Adam optimizer

opt = torch.optim.Adam([W1, b1, W2, b2, x0], lr=0.01, betas=(0.9, 0.999), eps=1e-8)


#print("Parameters", opt.param_groups[0]["params"])

list_loss = [] ## This can be useful for plotting loss versus iterations.

for it in range(1, 3001): ## 3001

    loss = loss_fn() ## The forward pass
                    ## It integrates all 79 (trainign data) segments with dopri5, 
                    # compares the result to Y_target, and adds the weight penalty

   

    opt.zero_grad() #clears the gradients stored from the previous iteration

    loss.backward()   ## This replace my loss and grad function       
                   ## computes the gradient of the loss with respect to every tensor that has requires_grad=True

    opt.step() ## This is like the Adam step. 
                ## update each tensor in the list provided to the optimizer
    

    list_loss.append(loss.item())



###########################
## Join segments (used ofr plotting)

def join_segments(W, J): ## Drop reapeated last data point for each segment
    
    body = W[:J, :-1].reshape(-1, d)         
    return np.vstack([body, W[J - 1, -1]])    

 
#######################################
### Testing process
## Xte := These are the test data that we defined at the beginning

X_start = Xte[:, 0]                                       # true start of each test window (20, 3)


## At this point, we already have the trained parameters W1, b1, W2, and b2.
with torch.no_grad(): ## tells PyTorch not to calculate or store gradients
    ## When "f" is called, it uses the already-trained parameters.
    pred_val = forward(f, torch.tensor(normalize(X_start)), L)   ## Normalize X_start # (101, 20, 3), normalized

pred = denormalize(pred_val.numpy()).transpose(1, 0, 2)  # (20, 101, 3), same shape as Xte



######################################
# Plot for one test segment 

j = 15       ##  j goes from 0 to 19 ## There are 20 segments for test data   

t = np.arange(L + 1) * h

with torch.no_grad():
    save_plotting_data(
        data_dir, "dopri5", t, Xte, pred, normalize, sd,
        lambda states: f(0.0, W1.new_tensor(states)).numpy(),
    )

plt.figure(figsize=(8, 4.5))

for i, name in enumerate(["x", "y", "z"]):
    plt.plot(t, Xte[j, :, i], "k--", label="truth" if i == 0 else None)
    plt.plot(t, pred[j, :, i], f"C{i}", label=f"prediction {name}")
plt.xlabel(" Time")
plt.title(f"Test segment #{j}")
plt.legend()
plt.tight_layout()
plt.savefig("lorenz_evaluation_pytorch.png", dpi=130)
plt.close()



######################################
# Lorenz butterfly attractor for the test  data

J = 20     ## Refers to the number of segments ot join


truth_J = join_segments(Xtr, J)  
pred_J  = join_segments(pred, J)    

######################################
## 3D butterfly over the same segments

fig = plt.figure(figsize=(13, 6))
for n, (traj, title, col) in enumerate([(truth_J, " Data (True)", "k"),
                                        (pred_J, "Neural ODE prediction (testing process)", "C0")]):
    ax = fig.add_subplot(1, 2, n + 1, projection="3d")
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color=col, lw=0.6)
    ax.set_xlim(truth_J[:, 0].min(), truth_J[:, 0].max())
    ax.set_ylim(truth_J[:, 1].min(), truth_J[:, 1].max())
    ax.set_zlim(truth_J[:, 2].min(), truth_J[:, 2].max())
    ax.set_xlabel("x") 
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(title)
    ax.view_init(elev=25, azim=-60)

plt.tight_layout()

plt.savefig("dopri5_lorenz_butterfly_test.png", dpi=130)
plt.close()



#######################################
## Plot for one training segment


## At this point, we already have the trained parameters W1, b1, W2, and b2.
with torch.no_grad(): ## tells PyTorch not to calculate or store gradients
    ## When "f" is called, it uses the already-trained parameters.
    #pred_val = forward(f, torch.tensor(normalize(X_start_t)), L)    # (101, 20, 3), normalized
    pred_val = forward(f, Y[0].clone(), L)    # Y[0] is already normalized, (101, 79, 3)

pred = denormalize(pred_val.numpy()).transpose(1, 0, 2)  # (20, 101, 3), same shape as Xte



######################################
# Plot for one training segment 

j = 50      ##  j goes from 0 to 79 ## There are 79 segments for the training data 


t = np.arange(L + 1) * h

plt.figure(figsize=(8, 4.5))

for i, name in enumerate(["x", "y", "z"]):
    plt.plot(t, Xtr[j, :, i], "k--", label="truth" if i == 0 else None)
    plt.plot(t, pred[j, :, i], f"C{i}", label=f"prediction {name}")
plt.xlabel(" Time")
plt.title(f"Training segment #{j}")
plt.legend()
plt.tight_layout()
plt.savefig("lorenz_training_fit_pytorch.png", dpi=130)
plt.close()


######################################
# Lorenz butterfly attractor for the training data

J = 79     ## Refers to the number of segments ot join



truth_J = join_segments(Xtr, J)  
pred_J  = join_segments(pred, J)   

######################################
## 3D butterfly over the same segments

fig = plt.figure(figsize=(13, 6))
for n, (traj, title, col) in enumerate([(truth_J, "Training data (True)", "k"),
                                        (pred_J, "Neural ODE prediction (training process)", "C0")]):
    ax = fig.add_subplot(1, 2, n + 1, projection="3d")
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color=col, lw=0.6)
    ax.set_xlim(truth_J[:, 0].min(), truth_J[:, 0].max())
    ax.set_ylim(truth_J[:, 1].min(), truth_J[:, 1].max())
    ax.set_zlim(truth_J[:, 2].min(), truth_J[:, 2].max())
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(title)
    ax.view_init(elev=25, azim=-60)

plt.tight_layout()

plt.savefig("dopri5_lorenz_butterfly_training.png", dpi=130)
plt.close()
















