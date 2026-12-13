**Installation:** In terminal:

To run `code_RK4_Adams_ODE45.py`, you can simply run `python_julia_package_install_script.py` in Python to get everything you need.

Alternatively, to install `diffeqpy`, run in terminal:

`pip install diffeqpy`

This should automatically install `juliacall` in order to use the Julia backend. Double check if it is installed by running in Python

```
try:
    import juliacall
    print("juliacall is installed!")
except:
    print("juliacall not installed.")
```

If it is not installed, run in terminal

`pip install juliacall`

Look at the list of solvers available in https://docs.sciml.ai/DiffEqDocs/stable/solvers/ode_solve/. The diffeqpy base only contains the solvers in the Julia package `OrdinaryDiffEqDefault`. To add another Julia package for a solver you want, run in Python

```
from juliacall import Main as jl

jl.seval("import Pkg; Pkg.add("OrdinaryDiffEqPackage")")
```
You should only have to run this once. 

**Basic usage of diffeqpy to solve ODEs:**

Import the packages and any needed solvers by running

```
from diffeqpy import ode
from juliacall import Main as jl

#get needed solvers from Julia
jl.seval("using OrdinaryDiffEqPackage1: SOL1, SOL2; using OrdinaryDiffEqPackage2: SOL3")
```

of course, filling in the relevant packages and solvers. For example, if I want to run RK4, since it is in `OrdinaryDiffEqLowOrderRK` I would run:

```
from diffeqpy import ode
from juliacall import Main as jl

#get needed solver from Julia
jl.seval("using OrdinaryDiffEqLowOrderRK: RK4")
```

Convert your ODE into a first order system

$$\dot{\mathbf{u}} = \mathbf{f}(\mathbf{u}, t)$$

if it isn't a first order system already. Then to define the system, write a function `f(u, p, t)` that takes as arguments the state vector $\mathbf{u}$, the parameters $p$, and the time $t$ (Yes, you still need the t argument if your system is autonomous). Then you need to call `ode.ODEProblem` to define your ODE problem, and call `ode.solve(problem, solver)` to get your solution. IMPORTANT: Wrap your solver in a Julia call when plugging into `ode.solve`: `jl.seval("RK4()")` rather than `ode.RK4()`.

As a simple example, suppose we want to solve the predator-prey system

$$\begin{align*}\dot{x} &= \alpha x - \beta xy\\
\dot{y} &= -\gamma y + \delta xy,\\
x(0) = 1, y(0) = 1\end{align*}$$

using RK4:

```
from diffeqpy import ode
from juliacall import Main as jl

#get needed solver from Julia
jl.seval("using OrdinaryDiffEqLowOrderRK: RK4")

def f(u, p, t): #input vector u, output du, i.e. u dot
    x, y = u
    alpha, beta, gamma, delta = p
    dx = alpha * x - beta * x * y
    dy = - gamma * y + delta * x * y
    du = [dx, dy]
    return du

tspan = (0.0, 10.0) #set up the timespan as a tuple: lowest value then highest value
u0 = (1.0, 1.0) #initial condition
p = (2/3, 4/3, 1.0, 1.0) #parameters
prob = ode.ODEProblem(f, u0, tspan, p) #set up the problem
sol = ode.solve(prob, jl.seval("RK4()"), saveat = 0.01) #here saveat is the timestep you want the solver to save each step of the timeseries at.
```

You can now plot the solution. Here `sol.t` is the vector of times, and `sol.u` contains the solution at each of those times:

```
import matplotlib.pyplot as plt

plt.plot(sol.t, sol.u)
plt.show()
```

For faster evaluation, you can create an in-place function instead for $\mathbf{f}$:

```
def f(du, u, p, t):
    x, y = u
    alpha, beta, gamma, delta = p
    du[0] = alpha * x - beta * x * y
    du[1] = - gamma * y + delta * x * y
```

Then the rest of the process is the same. 

To convert the solution to a pandas dataframe:

```
import pandas as pd

time_array = np.asarray(sol.t)
state_array = np.asarray(ode.transpose(ode.stack(sol.u)))
sol_df = pd.DataFrame(state_array, columns = ["x", "y"])
sol_df.insert(0, "t", timearray)
```
