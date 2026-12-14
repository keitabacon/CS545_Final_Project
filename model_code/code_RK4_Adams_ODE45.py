####
# note: this code has Julia package dependencies. Please run "python_julia_package_install_script.py" 
# in the package_installation folder to install the needed packages on your Python kernel and Julia backend 
# before running this script.
####

from pathlib import Path

import autograd.numpy as np
from diffeqpy import ode
import pandas as pd
from autograd import make_vjp
import matplotlib.pyplot as plt
from juliacall import Main as jl
from itertools import pairwise

#get needed solvers from Julia
jl.seval("using OrdinaryDiffEqLowOrderRK: RK4, DP5; using OrdinaryDiffEqAdamsBashforthMoulton: VCAB4")

#number of hidden neurons
H = 40

#timestep
h = 0.01

#load in data
DATA_DIR = Path(__file__).resolve().parent / "data"
pure_df = pd.read_csv(DATA_DIR / "lorenz_data_pure.csv") #dataset without noise
noisy_dfs = []
for i in range(0,2):
    noisy_dfs.append(pd.read_csv(DATA_DIR / f"lorenz_data_noise_{i}.csv"))

def sigmoid(v):
    return 1/(1 + np.exp(-v))

#neural net predicting the vector field
def f_neural(u, p, t):
    """
    Neural net predicting the vector field. The neural net has one hidden layer with 40 neurons. Input layer has 4 neurons: 3 state variables, 1 time.
    Output has 3 neurons: dx, dy, dz. 

    :param u: value of state variables
    :param p: list of input, hidden weight matrices and biases. input is H x 4 (H hidden neurons, 4 input neurons) 
    and hidden is 3 x H (3 outputs for vector field, H hidden neurons). input bias Hd vector, hidden bias 3d vector
    :param t: time
    :return du: slopes
    """
    input_weights, input_bias, hidden_weights, hidden_bias = p
    input_data = np.concatenate([u, [t]]) #state variables, time, and bias
    hidden_layer_values = sigmoid(input_weights @ input_data + input_bias) #input to hidden units, with bias
    du = hidden_weights @ hidden_layer_values + hidden_bias

    return du

def f_neural_ip(du, u, p, t):
    """
    Neural net predicting the vector field. The neural net has one hidden layer with 40 neurons. Input layer has 5 neurons: 3 state variables, 1 time, 1 bias.
    Output has 3 neurons: dx, dy, dz. In-place version for Julia solver compatibility.

    :param u: value of state variables
    :param p: list of input, hidden weight matrices and biases. input is H x 4 (H hidden neurons, 4 input neurons) 
    and hidden is 3 x H (3 outputs for vector field, H hidden neurons). input bias Hd vector, hidden bias 3d vector
    :param t: time
    :param du: in-place vector of time derivative
    """
    du_vector = f_neural(u, p, t)
    for i in range(3): #Julia in-place needs this format.
        du[i] = du_vector[i]

def unpack_aug_state(state_var, loss_grad, p):
    input_weights, input_bias, hidden_weights, hidden_bias = p
    input_weights_flat = input_weights.flatten()
    hidden_weights_flat = hidden_weights.flatten()
    aug_state_vector = np.concatenate((state_var, loss_grad, input_weights_flat, input_bias, hidden_weights_flat, hidden_bias))
    return aug_state_vector

def pack_aug_state(aug_state_vector):
    state_var = aug_state_vector[0:3]
    loss_grad = aug_state_vector[3:6]
    input_weights = np.vstack([aug_state_vector[(6 + i * 4):(6 + (i + 1) * 4)] for i in range(H)])
    input_bias = aug_state_vector[(6+4*H):(6+5*H)]
    hidden_weights = np.vstack([aug_state_vector[(6 + H * 5 + i * H):(6 + H * 5 + (i + 1) * H)] for i in range(3)])
    hidden_bias = aug_state_vector[-3:]
    p = (input_weights, input_bias, hidden_weights, hidden_bias)
    return state_var, loss_grad, p

def aug_dynamics(daug, aug_state_vector, p, t):
    z, a, p_state = pack_aug_state(np.asarray(aug_state_vector))
    #get jacobian-vector products for aug_dynamics
    df_neural_du, ___ = make_vjp(f_neural, argnum = 0)(z, p_state, t)
    df_neural_dp, ___ = make_vjp(f_neural, argnum = 1)(z, p_state, t)
    N = len(aug_state_vector)
    daug_vector = unpack_aug_state(f_neural(z, p, t), df_neural_du(-a), df_neural_dp(-a))
    for i in range(N): #Julia in-place needs this format.
        daug[i] = daug_vector[i]

def reverse_mode_derivative(p, t0, tf, final_state, dL_dutf, solver, adapt = False):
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
    input_weights, input_bias, hidden_weights, hidden_bias = p
    s0 = unpack_aug_state(final_state, dL_dutf, (np.zeros_like(input_weights), np.zeros_like(input_bias), np.zeros_like(hidden_weights), np.zeros_like(hidden_bias)))
    tspan = (tf, t0) #want to **backward** solve, not forward solve
    backsolve_prob = ode.ODEProblem(aug_dynamics, s0, tspan, p)
    backsolve_sol = ode.solve(backsolve_prob, solver, dt = h, adaptive = adapt, save_everystep = False, save_start = False)
    backsolve_array = np.asarray(ode.transpose(ode.stack(backsolve_sol.u)))
    aug_state_0 = backsolve_array[-1, :] #get state at t0
    ___, dL_dut0, dL_dp = pack_aug_state(aug_state_0)
    return dL_dut0, dL_dp

def loss(pred_traj_ts, compared_data, input_weights, hidden_weights):
    N = np.shape(pred_traj_ts)[0] #number of time steps to compare
    L = np.sum([np.linalg.norm(pred_traj_ts[i, 1:] - compared_data[i, 1:])**2 for i in range(N)]) / N + 0.00005 * (np.linalg.norm(input_weights) ** 2 + np.linalg.norm(hidden_weights) ** 2)
    return L

def ode_sol_to_df(ode_sol):
    time_array = np.asarray(ode_sol.t)
    state_array = np.asarray(ode.transpose(ode.stack(ode_sol.u)))
    df = pd.DataFrame(state_array, columns = ["x", "y", "z"])
    df.insert(0, "t", time_array)
    return df

def adam_optimizer(weights, past_m, past_v, dL_dp, it, alpha = 0.01, beta_1 = 0.9, beta_2 = 0.999, eps = 1e-8):
    m = beta_1 * past_m + (1-beta_1) * dL_dp #first moment (mean) estimate
    v = beta_2 * past_v + (1-beta_2) * dL_dp ** 2 #second moment (variance) estimate
    #bias corrections
    m_hat = m / (1 - beta_1 ** it)
    v_hat = v / (1 - beta_2 ** it)
    updated_weights = weights - alpha * m_hat / (np.sqrt(v_hat) + eps)
    return updated_weights, m, v


def train_neural_ODE(data, t0, tf, solver, max_epochs, adapt = False):
    #initialize neural net weights and biases. sample from Unif(-0.5, 0.5) distribution
    input_weights = np.random.random_sample((H, 4)) - 0.5
    input_bias = np.random.random_sample(H) - 0.5 
    hidden_weights = np.random.random_sample((3, H)) - 0.5
    hidden_bias = np.random.random_sample(3)

    #take only needed data for desired segment
    train_data = data.loc[(data['t'] >= t0) & (data['t'] <= tf)].to_numpy()
    N = np.shape(train_data)[0]

    #normalize training data
    #get global mean, std of state variables to normalize
    mu_data = data.to_numpy()[:, 1:].mean(axis = 0)
    sigma_data = data.to_numpy()[:, 1:].std(axis = 0)
    train_data_normalized = np.append(np.transpose([train_data[:, 0]]), (train_data[:, 1:] - mu_data) / sigma_data, axis = 1) #normalized data

    #initialize timespan for integration
    tspan = (t0, tf)

    #get initial value from normalized data
    u0 = train_data_normalized[0, 1:]

    #initialize list of losses
    losses = []

    #initialize epoch
    epoch = 0

    #initialize 1st and 2nd moments for Adams optimizer
    input_weights_m = np.zeros_like(input_weights)
    input_weights_v = np.zeros_like(input_weights)
    input_bias_m = np.zeros_like(input_bias)
    input_bias_v = np.zeros_like(input_bias)
    hidden_weights_m = np.zeros_like(hidden_weights)
    hidden_weights_v = np.zeros_like(hidden_weights)
    hidden_bias_m = np.zeros_like(hidden_bias)
    hidden_bias_v = np.zeros_like(hidden_bias)

    reverse_time_indices = [int(frac*(N-1)) for frac in np.linspace(1, 0, 10)]

    #training
    while (len(losses) < 2) or (np.abs(losses[-1] - losses[-2]) > 1e-4) or (epoch < max_epochs - 1):
        #forward pass
        p = (input_weights, input_bias, hidden_weights, hidden_bias)
        forward_ODEProblem = ode.ODEProblem(f_neural_ip, u0, tspan, p)
        forward_sol = ode.solve(forward_ODEProblem, solver, dt = h, adaptive = adapt, saveat = h)
        pred_traj_ts = ode_sol_to_df(forward_sol).to_numpy()
        
        #compute loss
        current_loss = loss(pred_traj_ts, train_data_normalized, input_weights, hidden_weights)
        print(current_loss)
        losses = np.append(losses, [current_loss]) #add loss to list of losses

        #backward pass
        #reverse-mode derivative (algorithm 1, Chen et al. 2018), adjusted for some intermediate time steps since loss derivative depends on the states. 
        #(several intermediate time steps are skipped to save computational cost)
        #initialize dL_dp
        dL_dp = (np.zeros_like(input_weights), np.zeros_like(input_bias), np.zeros_like(hidden_weights), np.zeros_like(hidden_bias))
        #initialize gradient
        current_dL_dutf = (2/N) * (pred_traj_ts[-1, 1:] - train_data_normalized[-1, 1:])
        for tf_index, t0_index in pairwise(reverse_time_indices):
            current_final_state  = pred_traj_ts[tf_index, 1:]
            current_tf = forward_sol.t[tf_index]
            current_t0 = forward_sol.t[t0_index]
            dL_dutf_update, dL_dp_update = reverse_mode_derivative(p, current_t0, current_tf, current_final_state, current_dL_dutf, solver, adapt = adapt)
            local_loss_grad = (2/N) * (pred_traj_ts[t0_index, 1:] - train_data_normalized[t0_index, 1:])
            current_dL_dutf = local_loss_grad + dL_dutf_update
            dL_dp = tuple(g + g_up for g, g_up in zip(dL_dp, dL_dp_update))
        dL_dinput_weights, dL_dinput_bias, dL_dhidden_weights, dL_dhidden_bias = dL_dp

        #adding analytic weight portions of derivative
        dL_dinput_weights += 0.0001 * input_weights 
        dL_dhidden_weights += 0.0001 * hidden_weights 

        #weight and bias updates
        input_weights, input_weights_m, input_weights_v = adam_optimizer(input_weights, input_weights_m, input_weights_v, dL_dinput_weights, epoch + 1)
        input_bias, input_bias_m, input_bias_v = adam_optimizer(input_bias, input_bias_m, input_bias_v, dL_dinput_bias, epoch + 1)
        hidden_weights, hidden_weights_m, hidden_weights_v = adam_optimizer(hidden_weights, hidden_weights_m, hidden_weights_v, dL_dhidden_weights, epoch + 1)
        hidden_bias, hidden_bias_m, hidden_bias_v = adam_optimizer(hidden_bias, hidden_bias_m, hidden_bias_v, dL_dhidden_bias, epoch + 1)
        epoch += 1

    input_weights_final = input_weights
    input_bias_final = input_bias
    hidden_weights_final = hidden_weights
    hidden_bias_final = hidden_bias
    p_final = (input_weights_final, input_bias_final, hidden_weights_final, hidden_bias_final)
    final_ODEProblem = ode.ODEProblem(f_neural_ip, u0, tspan, p_final)
    final_sol = ode.solve(final_ODEProblem, solver, dt = h, adaptive = adapt, saveat = h)
    final_ts = ode_sol_to_df(final_sol)
    final_ts[["x", "y", "z"]] = final_ts[["x", "y", "z"]] * sigma_data + mu_data #denormalize final solution
    print(f"Converged in {epoch + 1} epochs.")

    return losses, final_ts, p_final

def test_neural_ODE(data, t0, tf, p_final, solver, adapt = False):
    #normalize test data
    test_data = data.loc[(data.t >= t0) & (data.t <= tf)].to_numpy()
    mu_data = data[:, 1:].to_numpy().mean(axis = 0)
    sigma_data = data[:, 1:].to_numpy().std(axis = 0)
    test_data_normalized = np.append(np.transpose([test_data.to_numpy()[:, 0]]), (test_data.to_numpy()[:, 1:] - mu_data) / sigma_data, axis = 1) #normalized data

    #solve the ODE over segment [t0, tf]
    u0 = test_data_normalized[0, 1:]
    tspan = (t0, tf)
    test_ODEProblem = ode.ODEProblem(f_neural_ip, u0, tspan, p_final)
    test_sol = ode.solve(test_ODEProblem, solver, dt = h, adaptive = adapt, saveat = h)
    test_sol_df = ode_sol_to_df(test_sol)
    test_sol_df[["x", "y", "z"]] = test_sol_df[["x", "y", "z"]] * sigma_data + mu_data

    #compute loss
    test_loss = loss(test_sol_df.to_numpy(), test_data)
    return test_loss, test_sol_df

def plot_segment_trajectories(pred_ts, t0, tf):
    #get data for only the segment
    segment_data = pure_df.loc[(pure_df["t"] >= t0) & (pure_df["t"] <= tf)]

    #plot the trajectories
    fig, ax = plt.subplots()
    ax.set_title(f"Predicted vs actual segment on [{t0}, {tf}]")
    ax.set_xlim(t0, tf)
    ax.set_xlabel("t")
    ax.set_ylabel("x, y, z")
    vars = ["x", "y", "z"]
    colors = {"x": "green", "y": "blue", "z": "red"}
    for var in vars:
        ax.plot(segment_data.t, pred_ts[var], linestyle = "solid", label = f"predicted {var}", color = colors[var])
        ax.plot(segment_data.t, segment_data[var], linestyle = "dashed", label = f"observed {var}", color = colors[var])
    ax.legend()
    fig.show()

def save_results(solver, losses, trajectory):
    output = DATA_DIR / "csv"
    output.mkdir(exist_ok=True)
    history = pd.DataFrame({"epoch": range(1, len(losses) + 1), "loss": losses})
    history.to_csv(output / f"lorenz_losses_{solver}_pure.csv", index=False)
    trajectory.to_csv(output / f"lorenz_trajectory_{solver}_pure.csv", index=False)
    print(f"Saved {solver} losses and trajectory to {output}")


#test implementation for RK4

RK4_losses, RK4_ts, RK4_weights = train_neural_ODE(pure_df, 5.0, 6.0, jl.seval("RK4()"), 500)
save_results("rk4", RK4_losses, RK4_ts)
print(f"RK4 Losses: {RK4_losses}\n")
plot_segment_trajectories(RK4_ts, 5.0, 6.0)

#test implementation for DP5 (ODE45)
DP5_losses, DP5_ts, DP5_weights = train_neural_ODE(pure_df, 5.0, 6.0, jl.seval("DP5()"), 500)
save_results("dp5", DP5_losses, DP5_ts)
print(f"ode45 Losses: {DP5_losses}\n")
plot_segment_trajectories(DP5_ts, 5.0, 6.0)

#test implementation for implicit Adams
Adams_losses, Adams_ts, Adams_weights = train_neural_ODE(pure_df, 5.0, 6.0, jl.seval("VCAB4()"), 500, adapt = True)
save_results("adams", Adams_losses, Adams_ts)
print(f"Adams Losses: {Adams_losses}\n")
plot_segment_trajectories(Adams_ts, 5.0, 6.0)
plt.show()
