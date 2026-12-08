#import packages
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from diffeqpy import ode
from scipy import stats

#defining lorenz system
def lorenz(u, p, t):
    sigma, r, b = p
    x, y, z = u
    dx = sigma * (y - x)
    dy = r * x - y - x * z
    dz = x * y - b * z
    du = [dx, dy, dz]
    return du

#solve lorenz using Tsit5
u0 = [1.0, 0.0, 0.0] #initial condition
tspan = (0.0, 100.0) #timespan
p = (10.0, 28.0, 7/3) #parameters
lorenz_prob = ode.ODEProblem(lorenz, u0, tspan, p)
lorenz_sol = ode.solve(lorenz_prob, ode.Tsit5(), saveat = 0.01)

lorenz_time_array = np.asarray(lorenz_sol.t)
lorenz_state_array = np.asarray(ode.transpose(ode.stack(lorenz_sol.u)))

lorenz_df = pd.DataFrame(lorenz_state_array, columns = ["x", "y", "z"])
lorenz_df.insert(0, "t", lorenz_time_array)

#save pure data without noise into CSV
pure_data_filepath = 'model_code/data/lorenz_data_pure.csv'
lorenz_df.to_csv(pure_data_filepath, index = False)
print(f'CSV of pure Lorenz data successfully created at {pure_data_filepath}')

#add different spreads of Gaussian noise to the data, save each as csv
num_steps = len(lorenz_time_array)
stds = [1.0, 1.5, 2.0]
for i in range(len(stds)):
    #add noise into data
    gauss_noise = stats.norm.rvs(loc = 0.0, scale = stds[i], size = (num_steps, 3))
    lorenz_with_noise = lorenz_state_array + gauss_noise
    lorenz_noise_df = pd.DataFrame(lorenz_with_noise, columns = ["x", "y", "z"])
    lorenz_noise_df.insert(0, "t", lorenz_time_array)
    noisy_data_filepath = f'model_code/data/lorenz_data_noise_{i}.csv'
    lorenz_noise_df.to_csv(noisy_data_filepath, index = False)
    print(f'\nCSV {i} of noisy Lorenz data successfully created at {noisy_data_filepath}')