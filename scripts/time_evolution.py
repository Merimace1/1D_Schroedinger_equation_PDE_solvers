import numpy as np
import matplotlib.pyplot as plt

from sheet_1.methods14 import Hamiltonian_lattice_harmonic, solver_euler, solver_crank_nicolson, split_operator_evolution, exact_solution, squared_abs_value

if __name__ == "__main__":

    N = 20
    V = 2
    t = 10
    dt = 2e-4
    T = 10000
    freq = 500
    final_time = T*dt

    position_hamiltonian = V*(np.arange(N) - (N-1)/2)**2
    momentum_hamiltonian = -t*2*np.cos(2*np.pi*np.arange(N)/N)
    hamiltonian = Hamiltonian_lattice_harmonic(N,t,V)


    init_state = np.zeros((N,),dtype = complex)
    init_state[6] = 1

    # choice of method to compute time evolution
    result = split_operator_evolution(init_state,position_hamiltonian,momentum_hamiltonian,T,dt,freq)
    # result = solver_euler(init_state,hamiltonian,T,dt,freq)
    # result = solver_crank_nicolson(init_state,hamiltonian,T,dt,freq)

    result = np.zeros((T//freq + 1,N),dtype = complex)
    for i in range((T//freq +1)):
        result[i,:] = exact_solution(init_state,hamiltonian,i*freq *dt)



    print(np.linalg.norm(result[0]))
    print(np.linalg.norm(result[-1,:]))


    psi_squared = np.array([squared_abs_value(elem) for elem in result])

    fig, axs = plt.subplots(figsize = (12,8))

    im = axs.imshow(psi_squared, cmap='viridis', aspect='auto',origin = "lower",extent=[1, N, 0, T*dt])  
    cbar = fig.colorbar(im, ax=axs) 
    axs.set_xlabel(r"$|\Psi|^2$")
    axs.set_ylabel("time")
    axs.set_title("time evolution fo a wave function")



    plt.show()