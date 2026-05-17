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


    result_exact = np.zeros((T//freq + 1,N),dtype = complex)
    for i in range((T//freq +1)):
        result_exact[i,:] = exact_solution(init_state,hamiltonian,i*freq *dt)



    print(np.linalg.norm(result[0]))
    print(np.linalg.norm(result[-1,:]))


    psi_squared_custom = np.array([squared_abs_value(elem) for elem in result])
    psi_squared_exact = np.array([squared_abs_value(elem) for elem in result_exact])

    fig, axs = plt.subplots(1,2,figsize = (12,8))


    im_1 = axs[0].imshow(psi_squared_custom, cmap='viridis', aspect='auto',origin = "lower",extent=[1, N, 0, T*dt])  
    cbar = fig.colorbar(im_1, ax=axs[0]) 
    axs[0].set_xlabel(r"$|\Psi|^2$")
    axs[0].set_ylabel("time")
    axs[0].set_title("time evolution using custom method")


    im_2 = axs[1].imshow(psi_squared_exact, cmap='viridis', aspect='auto',origin = "lower",extent=[1, N, 0, T*dt])  
    cbar = fig.colorbar(im_2, ax=axs[1]) 
    axs[1].set_xlabel(r"$|\Psi|^2$")
    axs[1].set_ylabel("time")
    axs[1].set_title("time evolution using exact method")



    plt.show()