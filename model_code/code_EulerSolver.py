


## Load libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from plotting_exports import save_plotting_data
from mpl_toolkits.mplot3d import Axes3D  


## Description: This is the code for a neural ODE, using Euler for integration and Adam as the optimizer.


d = 3   # state dimension (x, y, z): number of inputs  and outputs for the neural ODE ()
## We have a single hidden layer with 40 neurons
H = 40   # neurons

#################################################
## Load data

data_dir = "C:/Users/ajiqu/OneDrive/Documents/PSU2026/Fall2026/ML/Final_project_ml/CS545_Final_Project/model_code/data"


df = pd.read_csv(f"{data_dir}/lorenz_data_pure.csv") ## lorenz_data_pure is data without noise

################################################################################
## Values for time
t = df["t"].values

all_data = df[["x", "y", "z"]].values    #  Data and its shape (10001, 3)


             
## This is the step size for time. dt=0.01
dt = t[1] - t[0]


#######################################################################
## Divide de data set into smaller portions (windows)
## Given that we have data from t=0 to t=100, we can designate the data from t=0 to t=80 as training data, 
# with the remainder used for the testing process.


## Given that the Lorenz system is chaotic and trajectories diverge very rapidly, 
# we train the neural network in shorter segments. Each segment will have 100 data points

starting_point, split = int(0 / dt), int(80.0 / dt)  ## starting point =0


#####################
## Divide de data set into smaller portions

def make_windows(all_data, start, stop, M=101, step_v=100): ## X:= data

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

mu = Xtr.reshape(-1, d).mean(axis=0)   ## mean of x, y, z, shape (3,) # Mean of each column

sd = Xtr.reshape(-1, d).std(axis=0)# std  of x, y, z, shape (3,) ## std fo each column



## Normalize data
def normalize(data):

    return (data - mu) / sd


########
def denormalize(Z):
    return Z * sd + mu


## These are the target values; they will be used in the loss function.
## Normalize the target values
Y = normalize(Xtr).transpose(1, 0, 2)   # (101, 79, 3)

#print("Shape of Y", Y.shape)


### Define the activation function

def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))  


## Derivative of the sigmoid function
def sigmoid_prime(u):
    
    return u * (1 - u)   


## Define parameters for the neural ODE

def init_params(rng):
    return {
        "W1": rng.uniform(-0.5, 0.5, (H, d)),  # input -> hidden weights
        "b1": rng.uniform(-0.5, 0.5, H),      # hidden biases
        "W2": rng.uniform(-0.5, 0.5, (d, H)),  # hidden -> output weights
        "b2": rng.uniform(-0.5, 0.5, d),      # output biases
    }

## The neural network
## The neural network predicts the slopes (x dot, y dot, z dot)
def f(p, Z):
    
    a = Z @ p["W1"].T + p["b1"]     ## # input to the hidden units, ( #portion, 40)
  
    u = sigmoid(a)      # hidden outputs, between 0 and 1

    o = u @ p["W2"].T + p["b2"]    # linear output layer (no activation)

    return o  ## These are the slopes ## shape (79, 3) for the training data



#########################################################

h = dt    # Euler step = 0.01
M, n, d = Y.shape      # 101 points per portion, 79 portions, 3 coordinates

L = M - 1      # 100 Euler steps per window (1.0 time unit)


###################################################
### The forward pass

def forward(p, x0, n_steps=L):
    ## To store all the trajectories for each segment
    Z = np.empty((n_steps + 1,) + x0.shape)       # (101, 79, 3)

    Z[0] = x0          # initial states of all portions
                       ## The first data point of each segment/portion serves as an initial condition.
    for l in range(n_steps):
        ## Here we define the Euler solver
        ## Here we compute x1,x2,x3, ...; y1,y2,y3,...; z1, z2, z3, ... for each segment or portion
        Z[l + 1] = Z[l] + h * f(p, Z[l])   # new state = old state + h * slope given by the network
    return Z  ## shape   # (101, 79, 3)




###################################################
## All parameters:= newural ODE weights + one x0 per segment/portion

def init_all_params(rng):

    p = init_params(rng)    # W1, b1, W2, b2

    p["x0"] = Y[0].copy()  # (74, 3): start each segment at its first observation ## add an extra field
    return p



####################################################
### Loss function
## Predicted trajectory minus target values
def data_loss(Z, Y_target):

    return np.sum((Z - Y_target) ** 2) / (Z.shape[0] * Z.shape[1])  ##Z.shape[0] = 101 , Z.shape[1]=79




# The weight-decay term ## L2 regularization
def weight_penalty(p):

    return np.sum(p["W1"] ** 2) + np.sum(p["W2"] ** 2)      



# Here we define the total loss function
def loss(p, L, wd=1e-5): ## parameters, ## Euler steps, weight decay hyperparameter

    Z = forward(p, p["x0"], L)  # (L+1, 74, 3)

    loss_val = data_loss(Z, Y[:L + 1])

    return loss_val + wd * weight_penalty(p) ## return the loss function


########################################################
## The backward pass

def loss_and_grads(p, L, wd=1e-5):

    # The forward pass: trajectories and loss
    Z = forward(p, p["x0"], L)   # (L+1, n, d) ##
  
    ## loss = sum || Z - Y||^2 + penalty term

    loss = data_loss(Z, Y[:L + 1]) + wd * weight_penalty(p)

    # Gradient storage, one array per parameter
    g = {}

    for k in p:

        g[k] = np.zeros_like(p[k]) ## Build array of zeros per parameter


    #  Gradient of the penalty term
    g["W1"] += 2 * wd * p["W1"]

    g["W2"] += 2 * wd * p["W2"]

    # Gradient of the data term
    resid = Z - Y[:L + 1] ## Residual

    ## This is basically the derivative of the loss function with respect to the states (x, y, z).
    data_grad = 2 * resid / (Z.shape[0] * Z.shape[1])   # (L+1, n, d) ## (101, 79, 3)

  

    # adjoint A = dLoss/dZ[l], computed from the last step backwards

    #A is the adjoint: how much the loss changes if a given state changes.
    ## For the last state, Z[L], nothing comes after it, so it can only influence the loss directly,
    #  through its own comparison with the data.
   

    A = data_grad[L] ## Start with the data from the last state(L=100), shape (79,3)

    for l in range(L - 1, -1, -1): ## start, stop, step ## 

        # at the top of the loop, A is the adjoint of Z[l+1]
        u = sigmoid(Z[l] @ p["W1"].T + p["b1"])     # hidden outputs at step l (recomputed), (n, H)
        s = sigmoid_prime(u)       # u * (1 - u), (n, H)

        # parameter gradients: Z[l+1] = Z[l] + h * (W2 @ u + b2)
        g["W2"] += h * A.T @ u              # (d, n) @ (n, H) -> (d, H)

        g["b2"] += h * A.sum(axis=0)      # (d,)

        delta = (A @ p["W2"]) * s       # error signal at the hidden layer, (n, H)

        g["W1"] += h * delta.T @ Z[l]      # (H, n) @ (n, d) -> (H, d)

        g["b1"] += h * delta.sum(axis=0)   # (H,)


        # pass the adjoint back one step: A becomes the adjoint of Z[l]
        A = A + h * delta @ p["W1"] + data_grad[l]  ## each iteration replaces A by the adjoint of the previous state

    g["x0"] = A         # after the loop A is dLoss/dZ[0] = dLoss/dx0, (n, d)

    
    return loss, g



def adam_init(p):

    m = {}
    v = {}

    for k in p:
        m[k] = np.zeros_like(p[k])
        v[k] = np.zeros_like(p[k])

    return m, v



## here we define teh Adam optimizer
def adam_step(p, g, m, v, it, eta=0.01, beta1=0.9, beta2=0.999, eps=1e-8):

    for k in p:  # # len(p) = 5 ## number of parameters

        m[k] = beta1 * m[k] + (1 - beta1) * g[k]

        v[k] = beta2 * v[k] + (1 - beta2) * g[k] ** 2

        m_hat = m[k] / (1 - beta1 ** it)

        v_hat = v[k] / (1 - beta2 ** it)

        p[k] = p[k] - eta * m_hat / (np.sqrt(v_hat) + eps) ## Update the parameters

    return



## Initialize all parameters
p = init_all_params(np.random.default_rng(0))

m, v = adam_init(p)

list_loss = [] ## It is a list that contains the error at each iteration

for it in range(1, 3001): ## 3000 iterations

    loss, g = loss_and_grads(p, L) ## Call the function for the backward pass

    list_loss.append(loss)

    adam_step(p, g, m, v, it) ## update the parameters


###########################
## Join segments (used ofr plotting)

def join_segments(W, J): ## Drop reapeated last data point for each segment
    
    body = W[:J, :-1].reshape(-1, d)         
    return np.vstack([body, W[J - 1, -1]])    



## At this point we have trained parameters "p"


######################################
### Testing process
## Xte := These are the test data that we defined at the beginning

X_start = Xte[:, 0]   # Get the true starting state of each test segment, (20, 3)

## Here we use the trained parameters for evaluation
pred_val = forward(p, normalize(X_start), L)   # Euler solver with the trained  neural ODE, normalized units. Shape (101, 20, 3)

## These are the predicted trajectories
pred = denormalize(pred_val).transpose(1, 0, 2)    # back to original units, (20, 101, 3) = same shape as Xte



######################################
# Plot for one test segment 

j = 10       ##  j goes from 0 to 19 ## There are 20 segments for test data   

t = np.arange(L + 1) * h

save_plotting_data(
    data_dir, "euler", t, Xte, pred, normalize, sd,
    lambda states: f(p, states),
)

plt.figure(figsize=(8, 4.5))

for i, name in enumerate(["x", "y", "z"]):
    plt.plot(t, Xte[j, :, i], "k--", label="True" if i == 0 else None)
    plt.plot(t, pred[j, :, i], f"C{i}", label=f"Predicted {name}")
plt.xlabel(" Time")
plt.title(f"Test segment #{j}")
plt.legend()
plt.tight_layout()
plt.savefig("lorenz_evaluation.png", dpi=130)
plt.close()


######################################
# Lorenz butterfly attractor for the test  data


######################################
## Join the first J segments into one continuous trajectory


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
    ax.set_xlabel("x"); 
    ax.set_ylabel("y"); 
    ax.set_zlabel("z")
    ax.set_title(title)
    ax.view_init(elev=25, azim=-60)

plt.tight_layout()

plt.savefig("lorenz_butterfly_test.png", dpi=130)
plt.close()


#########################################

## Plot for one training segment

pred_val = forward(p, p["x0"], L) ## start from the learned initial state X0

## These are the predicted trajectories
pred = denormalize(pred_val).transpose(1, 0, 2)    # back to original units, (79, 101, 3) = same shape as Xte



######################################
# Plot for one traning segment

j = 50      ##  j goes from 0 to 79 ## There are 79 segments for the training data   

t = np.arange(L + 1) * h

plt.figure(figsize=(8, 4.5))

for i, name in enumerate(["x", "y", "z"]):
    plt.plot(t, Xtr[j, :, i], "k--", label="True" if i == 0 else None)
    plt.plot(t, pred[j, :, i], f"C{i}", label=f"Predicted {name}")
plt.xlabel(" Time")
plt.title(f"Training segment #{j}")
plt.legend()
plt.tight_layout()
plt.savefig("lorenz_training_fit.png", dpi=130)
plt.close()



######################################
# Lorenz butterfly attractor for the training data


######################################
## Join the first J segments into one continuous trajectory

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
    ax.set_xlabel("x"); 
    ax.set_ylabel("y"); 
    ax.set_zlabel("z")
    ax.set_title(title)
    ax.view_init(elev=25, azim=-60)

plt.tight_layout()

plt.savefig("lorenz_butterfly_training.png", dpi=130)
plt.close()











