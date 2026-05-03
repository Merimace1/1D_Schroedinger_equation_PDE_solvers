import numpy as np
import matplotlib.pyplot as plt
from time import perf_counter

from sheet_1.methods11 import hamiltonian_spectrum_finite_elements
from sheet_1.methods12 import solve_Numerov, get_roots
from sheet_1.methods13 import Hamiltonian, generate_a_terms
from sheet_1.plotting import plot_bound_states
from scipy.sparse.linalg import eigsh



# In this script we try multiple methods to determine the energy spectrum of a harmonic potential with quartic perturbation. We compare the results of finite difference method, Numerov`s algorithm and direct diagonalization of the hamiltonian in the basis of harmonic oscillator eigenstates.
# We compare finite difference method, Numerov's algorithm and Ritz variational method with a basis of harmonic oscillator eigenstates.


if __name__ == "__main__":

    #define parameters of of the quartic potential
    lmb = 4


    # define parameters for finite difference and Numerov`s algorithm
    x_lower = -1.8
    x_upper = 1.8
    N = 1000
    domain = np.linspace(x_lower,x_upper,N)
    potential = 1/2*domain**2 + lmb*domain**4

    # get energy spectrum with finite difference method
    start = perf_counter()
    finite_diff_spectrum = hamiltonian_spectrum_finite_elements(N,x_lower,x_upper,potential)
    finite_diff_time = perf_counter() - start

    # get energy spectrum with Numerov`s algorithm
    start = perf_counter()
    upper_bound = np.max(potential)
    E_vector = np.linspace(0,upper_bound,1000)
    xf_vector = np.array([solve_Numerov(E,x_upper,x_lower,N,potential)[-1] for E in E_vector])
    numerov_spectrum = get_roots(xf_vector,E_vector,x_upper,x_lower,N,potential)
    numerov_time = perf_counter() - start

    # get energy spectrum with Ritz variational method
    start = perf_counter()
    number_of_basis_states = 100
    a_terms = generate_a_terms(4)   # this line generates all possible permutations of 4 terms corresponding to creation and annihilation operators of the harmonic oscillator
    hamilton = Hamiltonian(lmb,number_of_basis_states,a_terms)
    variational_spectrum, eigenvectors = eigsh(hamilton, k=number_of_basis_states//10, which='SM')
    variational_time = perf_counter() - start

    # print runtime comparison
    print("Runtime comparison:")
    print(f"  Finite-difference method: {finite_diff_time:.4f} s")
    print(f"  Numerov's algorithm:       {numerov_time:.4f} s")
    print(f"  Ritz variational method:   {variational_time:.4f} s")

    # plot results
    fig,axs = plt.subplots(figsize = (12,8))
    axs.plot(domain,potential,color = "k",label = "potential")
    plot_bound_states(finite_diff_spectrum[0],axs,"b",domain,"-",transparency = 0.5,lab = "finite difference method" + " with N = " + str(N))
    plot_bound_states(numerov_spectrum,axs,"r",domain,"--",transparency = 0.5,lab = "Numerov`s algorithm" + " with N = " + str(N))
    plot_bound_states(variational_spectrum,axs,"g",domain,"--",transparency = 0.5,lab = "Ritz variational method" + " with " + str(number_of_basis_states) + " basis states")

    #only display 5 lowest bound states for better visibility
    axs.set_ylim(0,variational_spectrum[4]+1)
    axs.set_xlabel("x")
    axs.set_ylabel("E [a.u.]")

    plt.legend()
    plt.show()