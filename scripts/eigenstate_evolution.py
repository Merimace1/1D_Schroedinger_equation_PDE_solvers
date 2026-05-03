import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from sheet_1.methods14 import Hamiltonian_lattice_harmonic, solver_euler, solver_crank_nicolson, split_operator_evolution, exact_solution, squared_abs_value

def plot_animation_real_imag(results, fig, ax,offset = 0):
    T, N = np.shape(results)

    x_values = np.arange(N)

    # Set up the figure and axis
    line1, = ax.plot(x_values, np.real(results[0, :]) + offset, color='b', label=r"$\Re(\Psi)$")
    line2, = ax.plot(x_values, np.imag(results[0, :]) + offset, color='r', label=r"$\Im(\Psi)$")

    # Function to update the y-data for each frame
    def update(frame):
        line1.set_ydata(np.real(results[frame, :]) + offset)  # Update y-data to the current row
        line2.set_ydata(np.imag(results[frame, :]) + offset )  # Update y-data to the current row
        return line1, line2,

    # Create the animation
    ani = FuncAnimation(fig, update, frames=range(T), blit=True)

    plt.show()


def plot_animation_prob_density(results,fig,ax,offset = 0):
    T,N = np.shape(results)

    x_values = np.arange(N)

    # Set up the figure and axis
    line, = ax.plot(x_values, squared_abs_value(results[0,:]) + offset, color='b', label=r"$|\Psi|^2$")

    # Function to update the y-data for each frame
    def update(frame):
        line.set_ydata(squared_abs_value(results[frame,:]) + offset)  # Update y-data to the current row
        return line,

    # Create the animation
    ani = FuncAnimation(fig, update, frames=range(T), blit=True)

    plt.show()


if __name__ == "__main__":

    N = 10
    V = 2
    t = 10
    dt = 2e-4
    T = 10000
    freq = 1000
    final_time = T*dt

    position_hamiltonian = V*(np.arange(N) - (N-1)/2)**2
    momentum_hamiltonian = -t*2*np.cos(2*np.pi*np.arange(N)/N)
    hamiltonian = Hamiltonian_lattice_harmonic(N,t,V)

    energy, state = np.linalg.eigh(hamiltonian)

    gs = state[:,0]

    print(energy[0])
    print(gs.T@hamiltonian@gs)




    # plt.scatter(np.arange(N),np.abs(state)[:,0]+energy[0])
    # plt.plot(np.arange(N),position_hamiltonian, color = "k", label = "potential")
    # plt.show()


    # init_state = np.zeros((N,),dtype = complex)
    # init_state[6] = 1

    # # choice of method to compute time evolution
    # result = split_operator_evolution(init_state,position_hamiltonian,momentum_hamiltonian,T,dt,freq)
    # # result = solver_euler(init_state,hamiltonian,T,dt,freq)
    # # result = solver_crank_nicolson(init_state,hamiltonian,T,dt,freq)

    # result_exact = np.zeros((T//freq + 1,N),dtype = complex)
    # for i in range((T//freq +1)):
    #     result_exact[i,:] = exact_solution(init_state,hamiltonian,i*freq *dt)


    # fig, axs = plt.subplots(figsize = (12,8))

    # offset = np.real(init_state.T@hamiltonian@init_state)



    # axs.set_xlabel(r"$|\Psi|^2$")
    # axs.set_ylabel("time")
    # axs.plot(np.arange(N),position_hamiltonian, color = "k", label = "potential")
    # # axs.set_ylim(-0.5, offset + 1)
    # plot_animation(result,fig,axs,offset=offset)


