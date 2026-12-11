import autograd.numpy as np
from scipy import stats
from scipy.special import expit
from diffeqpy import ode
import pandas as pd
from autograd import elementwise_grad

#load in data
pure_df = pd.read_csv("model_code/data/lorenz_data_pure.csv") #dataset without noise
noisy_dfs = []
for i in range(0,2):
    noisy_dfs.append(pd.read_csv(f"model_code/data/lorenz_data_noise_{i}.csv"))

#neural net predicting the vector field
def f_neural(u, p, t):
    """
    Neural net predicting the vector field. The neural net has one hidden layer with 40 neurons. Input layer has 5 neurons: 3 state variables, 1 time, 1 bias.
    Output has 3 neurons: dx, dy, dz.

    :param u: value of state variables
    :param p: list of input and hidden weight matrices. input is 40 x 4 (40 hidden neurons, 5 input neurons) and hidden is 41 x 3 (40 hidden + 1 bias, 3 outputs for vector field)
    :param t: time
    :return du: vector 
    """
    input_weights, hidden_weights = p
    input_data = np.concatenate([u, [t], [1.0]]) #state variables, time, and bias
    hidden_layer_values = expit(input_weights @ input_data) #input to hidden units
    np.append(hidden_layer_values, 1.0) #add bias neuron on hidden layer
    du = expit(hidden_weights @ hidden_layer_values)

    return du

df_neural_du = elementwise_grad(f_neural, 0)
df_neural_dp = elementwise_grad(f_neural, 1)

def reverse_mode_derivative(p, t0, tf, final_state, dL_dztf, solver):
    """
    Carries out reverse-mode derivative of an ODE initial value problem (Algorithm 1, Chen 2018)

    :param p: parameters of neural net f
    :param t0: initial time
    :param tf: stopping time
    :param final_state: final state z(tf)
    :param dL_dztf: gradient of loss function wrt final state z(tf)
    """
    input_weights, hidden_weights = p

    tspan = (tf, t0) #reverse integration timespan


    pass

def unpack_aug_state(state_var, loss_grad, p):
    input_weights, hidden_weights = p
    input_weights_flat = input_weights.flatten()
    hidden_weights_flat = hidden_weights.flatten()
    aug_state_vector = np.concatenate(state_var, loss_grad, input_weights_flat, hidden_weights_flat)
    return aug_state_vector

def pack_aug_state(aug_state_vector):
    state_var = aug_state_vector[0:3]
    loss_grad = aug_state_vector[3:6]
    input_weights = np.vstack([aug_state_vector[(6 + i * 40):(6 + (i + 1) * 40)] for i in range(5)])
    hidden_weights = np.vstack([aug_state_vector[(206 + i * 41):(206 + (i + 1) * 41)] for i in range(3)])
    p = [input_weights, hidden_weights]
    return state_var, loss_grad, p

def aug_dynamics(aug_state_vector, p, t):
    input_weights, hidden_weights = p
    z, a, p_state = pack_aug_state(aug_state_vector)
    
    pass

def loss(pred_traj_ts, data):
    N = np.shape(pred_traj_ts)[0]
    t0 = pred_traj_ts.t[0] # number of time series values
    L = np.sum([np.linalg.norm(pred_traj_ts[pred_traj_ts['t'] == t0 + 0.01*i] - data[data['t' == t0 + 0.01*i]])^2 for i in range(N)]) / N
    return L

def train_neural_ODE(data, t0, tf, solver, num_epochs):
    #initialize neural net weights. sample from Unif(-0.5, 0.5) distribution
    input_weights = np.random.random_sample(40, 5) - 0.5 
    hidden_weights = np.random.random_sample(41, 3) - 0.5

    #take only needed data for desired segment
    train_data = data.loc[data['t'] >= t0 and data['t'] <= tf]

    #normalize training data
    #get global mean, std of state variables to normalize
    mu_data = data[:, 1:4].mean(axis = 0)
    sigma_data = data[:, 1:4].mean(axis = 0)
    train_data_normalized = np.concatenate(train_data['t'], (train_data[:, 1:4] - mu_data) / sigma_data) #normalized data

    #initialize timespan for integration
    tspan = (t0, tf)

    #get initial value from normalized data
    u0 = train_data_normalized[train_data_normalized['t'] == t0]

    #initialize list of losses
    losses = []

    #training
    for epoch in range(num_epochs):
        #forward pass
        p = [input_weights, hidden_weights]
        forward_ODEProblem = ode.ODEProblem(f_neural, u0, tspan, p)
        forward_sol = ode.solve(forward_ODEProblem, solver, saveat = 0.01)
        forward_sol.u = sigma_data * forward_sol.u + mu_data #denormalize the solution 

        #compute loss
        #backward pass
        #reverse-mode derivative (algorithm 1, Chen 2018)
    pass
    #return ts, input_weights_final, hidden_weights_final