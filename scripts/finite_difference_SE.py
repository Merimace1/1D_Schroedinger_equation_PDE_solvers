import numpy as np
import matplotlib.pyplot as plt

from sheet_1.methods11 import hamiltonian_spectrum_finite_elements, exact_solution_well
from sheet_1.plotting import plot_bound_states


### within this script we use functions from methods11 to solve Schroedinger equation for potential well, as a sanity check we compare 
# it with the exact solution###


if __name__ == "__main__":
    
    N = 200
    x_lower = -5
    x_upper = 5
    domain = np.linspace(x_lower,x_upper,N)


    bound = 1
    V0 = 10
    V = np.zeros((N,))
    V[ (domain >= -bound) & (domain <= bound) ] = -V0


    finite_element_solution = hamiltonian_spectrum_finite_elements(N, x_lower, x_upper, V)
    exact_solution = exact_solution_well(V0,1e-3,visual = False)


    bound_states_finite_element = finite_element_solution[0][finite_element_solution[0] < 0]

    fig,axs = plt.subplots(figsize = (12,8))
    x_ax = np.linspace(x_lower,x_upper,200)

    axs.plot(x_ax,-V0*( (x_ax >= -bound) & (x_ax <= bound) ),color = "k",label = "potential well")
    plot_bound_states(bound_states_finite_element,axs,"b",x_ax,"-",transparency = 0.5,lab = "finite element solution" + " with N = " + str(N))
    plot_bound_states(exact_solution,axs,"r",x_ax,"--",transparency = 0.5,lab = "exact solution")
    
    axs.set_xlabel("x")
    axs.set_ylabel("E [a.u.]")
    plt.legend()
    plt.show()