#import packages
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from diffeqpy import ode

#defining lorenz system
def lorenz(u, p, t):
    sigma, r, b = p
    x, y, z = u
    dx = sigma * (y - x)
    dy = r * x - y - x * z
    dz = x * y - b * z
    du = [dx, dy, dz]
    return du

#solve lorenz using RK4
u0 = [1.0, 0.0, 0.0] #initial condition
tspan = (0.0, 100.0) #timespan
p = [10.0, 28.0, 7/3] #parameters
lorenz_prob = ode.ODEProblem(lorenz, u0, tspan, p)
lorenz_sol = ode.solve(lorenz_prob, ode.RK4())