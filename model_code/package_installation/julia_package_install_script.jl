import Pkg

neededPackages = [:DifferentialEquations, :OrdinaryDiffEqLowOrderRK, :OrdinaryDiffEqAdamsBashforthMoulton] 

for neededpackage in neededPackages
    (String(neededpackage) in keys(Pkg.project().dependencies)) || Pkg.add(String(neededpackage))
    @eval using $neededpackage
    print("Julia package $(String(neededpackage)) sucessfully installed and imported.\n")
end

print("Packages needed for solvers now installed! Happy training!\n")