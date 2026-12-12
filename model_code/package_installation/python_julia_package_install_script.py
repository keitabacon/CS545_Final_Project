import subprocess
import sys

try:
    #check if diffeqpy is installed.
    import diffeqpy
    print("diffeqpy is installed!")
except:
    print("diffeqpy is not installed. Installing now.")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "diffeqpy"])
    except:
        subprocess.check_call([sys.executable, "-m", "pip3", "install", "diffeqpy"])

from juliacall import Main as jl
jl.include("julia_package_install_script.jl")