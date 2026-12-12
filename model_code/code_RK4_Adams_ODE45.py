####
# note: this code has Julia package dependencies. Please run "python_julia_package_install_script.py" 
# in the package_installation folder to install the needed packages on your Python kernel and Julia backend 
# before running this script.
####

import autograd.numpy as np
from scipy.special import expit
from diffeqpy import ode
import pandas as pd
from autograd import elementwise_grad
import matplotlib.pyplot as plt
from juliacall import Main as jl

#get needed solvers from Julia
jl.seval("using OrdinaryDiffEqLowOrderRK: RK4, DP5; using OrdinaryDiffEqAdamsBashforthMoulton: VCAB4")
#number of hidden neurons
H = 40

#timestep
dt = 0.01

#load in data
pure_df = pd.read_csv("data/lorenz_data_pure.csv") #dataset without noise
noisy_dfs = []
for i in range(0,2):
    noisy_dfs.append(pd.read_csv(f"data/lorenz_data_noise_{i}.csv"))

#neural net predicting the vector field
def f_neural(u, p, t):
    """
    Neural net predicting the vector field. The neural net has one hidden layer with 40 neurons. Input layer has 5 neurons: 3 state variables, 1 time, 1 bias.
    Output has 3 neurons: dx, dy, dz. 

    :param u: value of state variables
    :param p: list of input and hidden weight matrices. input is H x 5 (H hidden neurons, 5 input neurons) and hidden is 3 x (H + 1) (3 outputs for vector field, H hidden neurons + 1 bias)
    :param t: time
    :return du: array
    """
    input_weights, hidden_weights = p
    input_data = np.concatenate([u, [t], [1.0]]) #state variables, time, and bias
    hidden_layer_values = np.append(expit(input_weights @ input_data), [1.0]) #input to hidden units, with bias
    du = expit(hidden_weights @ hidden_layer_values)

    return du

def f_neural_ip(du, u, p, t):
    """
    Neural net predicting the vector field. The neural net has one hidden layer with 40 neurons. Input layer has 5 neurons: 3 state variables, 1 time, 1 bias.
    Output has 3 neurons: dx, dy, dz. In-place version for Julia solver compatibility.

    :param u: value of state variables
    :param p: list of input and hidden weight matrices. input is H x 5 (H hidden neurons, 5 input neurons) and hidden is 3 x (H + 1) (3 outputs for vector field, H hidden neurons + 1 bias)
    :param t: time
    :param du: in-place vector of time derivative
    """
    du = f_neural(u, p, t)

df_neural_du = elementwise_grad(f_neural, 0)
df_neural_dp = elementwise_grad(f_neural, 1)

def unpack_aug_state(state_var, loss_grad, p):
    input_weights, hidden_weights = p
    input_weights_flat = input_weights.flatten()
    hidden_weights_flat = hidden_weights.flatten()
    aug_state_vector = np.concatenate((state_var, loss_grad, input_weights_flat, hidden_weights_flat))
    return aug_state_vector

def pack_aug_state(aug_state_vector):
    state_var = aug_state_vector[0:3]
    loss_grad = aug_state_vector[3:6]
    input_weights = np.vstack([aug_state_vector[(6 + i * 40):(6 + (i + 1) * 40)] for i in range(5)])
    hidden_weights = np.vstack([aug_state_vector[(206 + i * 41):(206 + (i + 1) * 41)] for i in range(3)])
    p = [input_weights, hidden_weights]
    return state_var, loss_grad, p

def aug_dynamics(daug, aug_state_vector, p, t):
    z, a, p_state = pack_aug_state(np.asarray(aug_state_vector))
    daug = unpack_aug_state(f_neural(z, p, t), -np.inner(a, df_neural_du(z, p_state, t)), -np.inner(a, df_neural_dp(z, p_state, t)))

def reverse_mode_derivative(p, t0, tf, final_state, dL_dutf, solver):
    """
    Carries out reverse-mode derivative of an ODE initial value problem (Algorithm 1, Chen 2018)

    :param p: parameters of neural net f_neural
    :param t0: initial time
    :param tf: stopping time
    :param final_state: final state u(tf)
    :param dL_dutf: gradient of loss function wrt final state u(tf)

    :return dL_dut0: gradient of loss wrt initial state
    :return dL_dp: gradient of loss wrt parameters p of neural net
    """
    input_weights, hidden_weights = p
    s0 = unpack_aug_state(final_state, dL_dutf, [np.zeros_like(input_weights), np.zeros_like(hidden_weights)])
    tspan = (tf, t0) #want to **backward** solve, not forward solve
    backsolve_prob = ode.ODEProblem(aug_dynamics, s0, tspan, p)
    backsolve_sol = ode.solve(backsolve_prob, solver)
    backsolve_array = ode_sol_to_df(backsolve_sol).to_numpy()
    aug_state_0 = backsolve_array[0, 1:4] #get state at t0
    ut0, dL_dut0, dL_dp = pack_aug_state(aug_state_0)
    return dL_dut0, dL_dp

def loss(pred_traj_ts, compared_data):
    pred_traj_ts = pred_traj_ts.to_numpy()
    t0 = pred_traj_ts[0, 0]
    tf = pred_traj_ts[-1, 0]
    N = np.shape(pred_traj_ts)[0] #number of time steps to compare
    L = np.sum([np.linalg.norm(pred_traj_ts[i, 1:4] - compared_data[i, 1:4])**2 for i in range(N)]) / N
    return L

def ode_sol_to_df(ode_sol, mu = 0.0, sigma = 1.0):
    time_array = np.asarray(ode_sol.t)
    state_array = np.asarray(ode.transpose(ode.stack(ode_sol.u)))
    state_array = sigma * state_array + mu #denormalizing if needed
    df = pd.DataFrame(state_array, columns = ["x", "y", "z"])
    df.insert(0, "t", time_array)
    return df

def adam_optimizer(weights, past_m, past_v, dL_dp, alpha = 0.01, beta_1 = 0.9, beta_2 = 0.999, eps = 1e-8):
    m = beta_1 * past_m + (1-beta_1) * dL_dp #first moment (mean) estimate
    v = beta_2 * past_v + (1-beta_2) * np.square(dL_dp) #second moment (variance) estimate
    #bias corrections
    m_hat = m/(1-beta_1) 
    v_hat = v/(1-beta_2)
    updated_weights = weights - alpha * m_hat / (np.sqrt(v_hat) + eps)
    return updated_weights, m_hat, v_hat


def train_neural_ODE(data, t0, tf, solver, num_epochs):
    #initialize neural net weights. sample from Unif(-0.5, 0.5) distribution
    input_weights = np.random.random_sample((H, 5)) - 0.5 
    hidden_weights = np.random.random_sample((3, H + 1)) - 0.5

    #take only needed data for desired segment
    train_data = data.loc[(data['t'] >= t0) & (data['t'] <= tf)].to_numpy()
    train_data_final = train_data[-1, 1:4] #final train data point needed for reverse mode differentiation algorithm
    N = np.shape(train_data)[0]

    #normalize training data
    #get global mean, std of state variables to normalize
    mu_data = data.to_numpy()[:, 1:4].mean(axis = 0)
    sigma_data = data.to_numpy()[:, 1:4].std(axis = 0)
    train_data_normalized = np.append(np.transpose([train_data[:, 0]]), (train_data[:, 1:4] - mu_data) / sigma_data, axis = 1) #normalized data

    #initialize timespan for integration
    tspan = (t0, tf)

    #get initial value from normalized data
    u0 = train_data_normalized[0, 1:4]

    #initialize list of losses
    losses = []

    #initialize 1st and 2nd moments for Adams optimizer
    input_weights_m = np.zeros_like(input_weights)
    input_weights_v = np.zeros_like(input_weights)
    hidden_weights_m = np.zeros_like(hidden_weights)
    hidden_weights_v = np.zeros_like(hidden_weights)

    #training
    for epoch in range(num_epochs):
        #forward pass
        p = (input_weights, hidden_weights)
        forward_ODEProblem = ode.ODEProblem(f_neural_ip, u0, tspan, p)
        forward_sol = ode.solve(forward_ODEProblem, solver, saveat = dt)
        pred_traj_ts = ode_sol_to_df(forward_sol, mu = mu_data, sigma = sigma_data)
        
        #compute loss
        current_loss = loss(pred_traj_ts, train_data)
        np.append(losses, current_loss) #add loss to list of losses

        #backward pass
        #reverse-mode derivative (algorithm 1, Chen 2018)
        current_final_state = pred_traj_ts.to_numpy()[-1, 1:4]
        current_dL_dutf = (2/N)*(current_final_state - train_data_final)
        dL_dut0, dL_dp = reverse_mode_derivative(p, t0, tf, current_final_state, current_dL_dutf, solver)

        #adam optimizers
        input_weights, input_weights_m, input_weights_v = adam_optimizer(input_weights, input_weights_m, input_weights_v, dL_dp)
        hidden_weights, hidden_weights_m, hidden_weights_v = adam_optimizer(hidden_weights, hidden_weights_m, hidden_weights_v, dL_dp)

    input_weights_final = input_weights
    hidden_weights_final = hidden_weights
    p_final = [input_weights_final, hidden_weights_final]
    final_ODEProblem = ode.ODEProblem(f_neural_ip, u0, tspan, p_final)
    final_sol = ode.solve(final_ODEProblem, solver, saveat = dt)
    final_ts = ode_sol_to_df(final_sol, mu = mu_data, sigma = sigma_data)

    return losses, final_ts, p_final

def test_neural_ODE(data, t0, tf, p_final, solver):
    #normalize test data
    test_data = data.loc[data.t >= t0 and data.t <= tf]
    mu_data = data[:, 1:4].mean(axis = 0)
    sigma_data = data[:, 1:4].mean(axis = 0)
    test_data_normalized = np.concatenate(test_data[0, :], (test_data[:, 1:4] - mu_data) / sigma_data) #normalized data

    #solve the ODE over segment [t0, tf]
    u0 = test_data_normalized[0, 1:4]
    tspan = (t0, tf)
    test_ODEProblem = ode.ODEProblem(f_neural, u0, tspan, p_final)
    test_sol = ode.solve(test_ODEProblem, solver, saveat = dt)
    test_sol_df = ode_sol_to_df(test_sol, mu = mu_data, sigma = sigma_data) #denormalize and convert to data frame

    #compute loss
    test_loss = loss(test_sol_df, test_data)
    return test_loss, test_sol_df

def plot_segment_trajectories(pred_ts, t0, tf):
    #get data for only the segment
    segment_data = pure_df.loc[pure_df.t >= t0 & pure_df.t <= tf]

    #plot the trajectories
    fig, ax = plt.subplots()
    ax.set_title(f"Predicted vs actual segment on [{t0}, {tf}]")
    ax.set_xlim(t0, tf)
    ax.set_xlabel("t")
    ax.set_ylabel("x, y, z")
    ax.legend()
    vars = ["x", "y", "z"]
    for var in vars:
        ax.plot(segment_data.t, [pred_ts.var, segment_data.var], linestyle = ["solid", "dashed"], label = [f"predicted {var}", f"true {var}"])
    fig.show()

#test implementation for RK4

# RK4_losses, RK4_ts, RK4_weights = train_neural_ODE(pure_df, 0, 1, jl.seval("RK4()"), 500)
# print(RK4_losses, RK4_ts, RK4_weights)

print(f"type of df_neural_du: {type(df_neural_du(np.zeros(3), [np.zeros((H, 5)), np.zeros((3, H+1))], 0.1))}\n")
print(f"type of df_neural_dp: {type(df_neural_dp(np.zeros(3), [np.zeros((H, 5)), np.zeros((3, H+1))], 0.1))}\n")
