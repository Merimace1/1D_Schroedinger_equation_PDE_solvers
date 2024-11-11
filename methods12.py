import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize
from methods11 import exact_solution_well
from methods11 import plot_bound_states

plt.rcParams.update({'font.size': 25})
plt.rcParams['lines.linewidth'] = 4

# uses Numerov`s algorithm to generate wavefunction
# E - energy of the wavefunction
# x_lower - lower boundary of the discretized axis
# x_upper - upper boundary of the discretized axis
# N - number of lattice points
# V0 - potential strength
def solve_well_xf(E:float,x_upper:float,x_lower:float,N:int,V0:float):
    
    x_axis = np.linspace(x_lower,x_upper,N)
    
    # define step size
    delta_x = (x_upper - x_lower)/(N-1)
    
    # initialize wavefunction
    psi = np.zeros((N,))
    
    # initialize first two points of the wavefunction
    psi[0] = 0
    psi[1] = delta_x/1000
    
    # define finite well potential 
    V = -V0*np.ones((N,))
    V[np.abs(x_axis) > 1] = 0
        
    # define RHS 
    def g(i):
        return -2*(V[i]-E)
    
    # iteratively solve for wavefunction with Numerov`s algorithm
    for i in range(2,N):
        mult_factor = 1/(1+delta_x**2/12*g(i))
        psi[i] = mult_factor*(psi[i-1]*(2-10*delta_x**2/12*g(i-1)) - psi[i-2]*(1+delta_x**2/12*g(i-2)))

    # return last point of the wavefunction
    return psi[-1]

# uses Numerov`s algorithm to generate wavefunction
# E - energy of the wavefunction
# x_lower - lower boundary of the discretized axis
# x_upper - upper boundary of the discretized axis
# N - number of lattice points
# V0 - potential strength
def solve_well(E:float,x_upper:float,x_lower:float,N:int,V0:float):
    
    #define x axis  
    x_axis = np.linspace(x_lower,x_upper,N)
    
    # define step size
    delta_x = (x_upper - x_lower)/(N-1)
    
    # initialize wavefunction
    psi = np.zeros((N,))
    
    # initialize first two points of the wavefunction
    psi[0] = 0
    psi[1] = delta_x
    
    # define finite well potential 
    V = -V0*np.ones((N,))
    V[np.abs(x_axis) > 1] = 0
        
    # define RHS 
    def g(i):
        return -2*(V[i]-E)
    
    # iteratively solve for wavefunction with Numerov`s algorithm
    for i in range(2,N):
        mult_factor = 1/(1+delta_x**2/12*g(i))
        psi[i] = mult_factor*(psi[i-1]*(2-10*delta_x**2/12*g(i-1)) - psi[i-2]*(1+delta_x**2/12*g(i-2)))

    #return wavefunctions
    return psi

# calculates energy spectrum of the problem
# xf_vector - values of final point of the wavefunction given energy E (xf_vector should match with E)
# E - energy vector containing pre-defined energy net
# x_lower - lower boundary of the discretized axis
# x_upper - upper boundary of the discretized axis
# N -number of points used in Numerov`s algorithm
# V0 - potential strength
def get_roots(xf_vector,E,x_upper:float,x_lower:float,N:int,V0:float):
	
    # defines list which holds the energy spectrum
    roots = []

    # iterate through the points in the vector of final wavefunction points
    for i in range(1,len(xf_vector)):
        # check if wavefunction for two neighbouring energies has different sign
    	if xf_vector[i]*xf_vector[i-1] < 0:
            # correctly sort upper and lower energy
    		tmp = [E[i],E[i-1]]
    		tmp.sort()

    		lower,upper = tmp
            # perform root finding algorithm
    		roots.append(optimize.brentq(solve_well_xf,lower,upper,args = (x_upper,x_lower,N,V0)))

    return roots



if __name__ == "__main__":

    # define parameters
    V0 = 10
    N = 800
    x_lower = -4
    x_upper = 5
    dx = (x_upper - x_lower)/(N - 1)

    x_ax = np.linspace(x_lower,x_upper,N)

    potential = -V0*np.ones((N,))
    mask = (x_ax > 1) | (x_ax < -1)
    potential[mask] = 0
    E = np.linspace(-V0,0,100)

    psi_xf = []
    for energy in E:
        psi_xf.append(solve_well_xf(energy,x_upper,x_lower,N,V0))

    roots = get_roots(psi_xf,E,x_upper,x_lower,N,V0)

    #######################################################################################################
    ############################### first part of the exercise    #########################################
    #######################################################################################################

    fig,axs = plt.subplots(figsize = (12,8))

    axs.plot(E,psi_xf)
    axs.set_ylim(-100,100)
    axs.set_xlabel(r"E [$e$]")
    axs.set_ylabel(r"$\Psi(x_f)$ [$\sqrt{l}$]")
    # axs.set_yscale("symlog")
    data = np.column_stack((E,psi_xf))

    plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.2_xf5_vary.png')
    np.savetxt('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.2_xf5_vary.csv', data, delimiter=',', header='energy,xf', comments='V0 = 10, x_lower = -4, x_upper = 5, N = 1000')

    plt.show()

    #######################################################################################################
    ############################### second part of the exercise    ########################################
    #######################################################################################################

    # fig,axs = plt.subplots(figsize = (12,8))

    # exact_spectrum = exact_solution_well(V0,1e-3)
    # plot_bound_states(roots,axs,"k",x_ax,":",lab = "Calculated")
    # plot_bound_states(exact_spectrum,axs,"r",x_ax,"-.",0.6, lab = "Exact")
    # axs.plot(x_ax,potential)
    # axs.set_ylabel(r"E [$e$]")
    # axs.set_xlabel(r"x [$a$]")
    # plt.legend()

    # plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.2_energy_spec_0.01.png')
    # np.savetxt('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.2_energy_spec_0.01.csv', roots, delimiter=',', header='energy,xf', comments='V0 = 10, x_lower = -4, x_upper = 4, N = 800')

    # plt.show()

    #######################################################################################################
    ############################### third part of the exercise    ########################################
    #######################################################################################################

    # fig,axs = plt.subplots(figsize = (12,8))

    # plot_bound_states(roots,axs,"k",x_ax,":",lab = "Eigenenergies")
    # wavefuncs = np.zeros((N,len(roots)))

    # for i in range(len(roots)):
    # 	psi = solve_well(roots[i],x_upper,x_lower,N,V0)
    # 	psi = psi/np.max(psi)
    # 	norm = np.sum(psi**2)*dx
    # 	psi = psi/norm
    # 	wavefuncs[:,i] = psi
    # 	axs.plot(x_ax,psi**2 + roots[i])

    # data = np.column_stack((x_ax,wavefuncs))

    # header_str = ""
    # for root in roots:
    # 	header_str = header_str + str(root)



    # axs.plot(x_ax,potential)
    # axs.set_xlabel(r"x [$l$]")
    # axs.set_ylabel(r"E [$e$]")
    # plt.legend()

    # # np.savetxt('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.2_wavefuncs.csv', data, delimiter=',', header='--,'+ header_str, comments='V0 = 10, x_lower = -4, x_upper = 4, N = 10')
    # # plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.2_wavefuncs.png')


    # plt.show()

