import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal
from scipy import optimize

# define parameters for matplotlib plotting
plt.rcParams.update({'font.size': 25})
plt.rcParams['lines.linewidth'] = 4

# This function takes iterable object "energy_spec" and plots it as a set of horizontal line
# axs - axes defined through matplotlib.pyplot.subplots 
# color - color of the lines
# x_ax - range over which the horizontal line is to be displayed
def plot_bound_states(energy_spec,axs,color,x_ax,style,transparency = 1,lab = None):

    # Plot horizontal bars
    for i in range(len(energy_spec)-1):
        axs.hlines(energy_spec[i], x_ax[0], x_ax[-1], color=color,ls = style,alpha = transparency)

    #plot the last horizontal bar outside of the loop to add label
    axs.hlines(energy_spec[-1], x_ax[0], x_ax[-1], color=color, ls = style,alpha = transparency,label = lab)

# Calculates energy spectrum and eigenvectors of hamiltonian defined in the finite difference framework
# N - number of grid points
# x_lower - lower boundary of the discretized axis
# x_upper - upper boundary of the discretized axis
# potential - array of length N, which corresponds to the potential evaluated at N points evenly space beggining at x_lower till x_upper
def hamiltonian_spectrum(N:int,x_lower:float,x_upper:float,potential) -> tuple:

    # discretization step
	delta_x = (x_upper - x_lower)/(N-1)

    # define diagonal and off diagonal elements of the hamiltonian according to the finite elements scheme
	diagonal = potential + np.ones((N,))/delta_x**2
	off_diag = -np.ones((N-1,))/(2*delta_x**2)

    # use function eigh_trigiadonal that computes eigenvalues and eigenvectors of tridiagonal matrix
	energy_spectrum = eigh_tridiagonal(diagonal,off_diag,eigvals_only=False)

	return energy_spectrum

# Calculates energy of the bound states for finite potential well with width 2*a, where a is the natural unit of the problem
# V0 is the depth of the potential
# delta is included for numerical convenience, because we deal with diverging functions, delta determines how close to the divergent point do we want to evaluate the function
# if visual is set to True, the problem is graphically shown
def exact_solution_well(V0:float,delta:float,visual = False) -> np.array:
    roots = []
    radius = 2*V0
    
    bounds = np.pi/2*np.arange(np.sqrt(radius)//(np.pi/2)+2)
    bounds[-1] = np.sqrt(radius)

    if visual:
    	fig,axs = plt.subplots(figsize = (12,8))

    	x_ax = np.linspace(0,bounds[-1]-delta,100)
    	axs.plot(x_ax,np.sqrt(radius-x_ax**2),color = "b", label = r'$\sqrt{u_0^2-v^2}$')

    def func_even(x):
        return np.sqrt(radius-x**2) - x*np.tan(x)
    
    def func_odd(x):
        return np.sqrt(radius-x**2) + x*1/np.tan(x)
    
    for i in range(len(bounds)//2):
        roots.append(optimize.brentq(func_even,bounds[2*i]+delta,bounds[2*i+1]-delta))
        if visual:
        	x_ax = np.linspace(bounds[2*i]+delta,bounds[2*i+1]-delta,50)
        	if i == 0:
        		axs.plot(x_ax,np.sqrt(radius - x_ax**2) - func_even(x_ax),color = "k",label = "$v \tan v$")
        	else:
        		axs.plot(x_ax,np.sqrt(radius - x_ax**2) - func_even(x_ax),color = "k")

    for i in range(len(bounds)//2-1):
        roots.append(optimize.brentq(func_odd,bounds[2*i+1]+1e-3,bounds[2*i+2]-1e-3))
        if visual:
        	x_ax = np.linspace(bounds[2*i+1]+delta,bounds[2*i+2]-delta,50)
        	if i == 0:
        		axs.plot(x_ax,np.sqrt(radius - x_ax**2) - func_odd(x_ax),color = "g",label = "$-v \cot v$")
        	else:
        		axs.plot(x_ax, np.sqrt(radius - x_ax**2) - func_odd(x_ax),color = "g")
    if visual:
	    roots.sort()
	    axs.set_ylim(0,np.sqrt(radius)+5)
	    axs.set_xlabel("$v$")
	    plt.legend()
	    plt.show()
    
    roots.sort()

    return np.array(roots)**2/2 - V0

# this function is used to check the dependence of the energy spectrum on the strength of the potential
# multiplication - multiplication*potential will be the maximum strength of the potential that will be examined by the function
# number_of_points - how many intermediate evaluations between 1*pontential and maultiplication*potential
# potential - array of length N, which corresponds to the potential evaluated at N points evenly space beggining at x_lower till x_upper
# number_of_states - how many eigenvalues are to be saved (starting from the lowest)
def potential_strength_dependence(multiplication:float,number_of_points:int,potential,number_of_states:int):

    # initialize array in which results are going to be stored
	result = np.zeros((number_of_points,number_of_states))

    # define the multiplicative factors
	multiplicative_factor = np.linspace(1,multiplication,number_of_points)

    # calculate spectrum for different potential strengths
	for i in range(len(multiplicative_factor)):
		calculated_spectrum = hamiltonian_spectrum(N,x_low,x_upp,multiplicative_factor[i]*V2)[0][:number_of_states]
		result[i,:] = calculated_spectrum

	return (multiplicative_factor,result)

if __name__ == "__main__":

    ###############################################################################
    #################             Implementation               ####################
    ###############################################################################


    # define parameters 
    N = 1000
    a = 1
    # x_low = -3*(np.pi/2+1)
    # x_upp = 3*(np.pi/2+1)
    x_low = -5
    x_upp = 5
    V0 = 1
    q = 1 

    x_ax = np.linspace(x_low,x_upp,N)
    V1 = np.zeros((N,))
    V1[np.abs(x_ax) < a] = -V0

    V2 = V0*np.sin(q*x_ax)**2


    ##############################################################################################
    #####################         Finite potential well         ##################################
    ##############################################################################################

    # # calculate spectrum
    # exact_spectrum = exact_solution_well(V0,1e-3)
    # calculated_spectrum = hamiltonian_spectrum(N,x_low,x_upp,V1)[0][:len(exact_spectrum)]

    # # print(calculated_spectrum)
    # # print(exact_spectrum)

    # # plot results
    # fig,axs = plt.subplots(figsize = (12,8))

    # plot_bound_states(calculated_spectrum,axs,"k",x_ax,":",lab = "Calculated")
    # plot_bound_states(exact_spectrum,axs,"r",x_ax,"-.",0.6, lab = "Exact")
    # axs.plot(x_ax,V1)
    # axs.set_xlabel("x [a]")
    # axs.set_ylabel("E [e]")
    # plt.legend(loc='upper right')
    # plt.tight_layout()

    # data = np.column_stack((exact_spectrum,calculated_spectrum))

    # plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.1potential_well_bound_states_0.01.png')
    # np.savetxt('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.1potential_well_bound_states_0.01.csv', data, delimiter=',', header='exact_spectrum,calculated_spectrum', comments='V0 = 10, x_lower = -5, x_upper = 5, N = 10')

    # plt.show()

    ##############################################################################################
    #####################           error finite well           ##################################
    ##############################################################################################

    N_values = np.linspace(10,N,100)
    gs_energies = []
    exact_spectrum = exact_solution_well(V0,1e-3)

    fig,axs = plt.subplots(figsize = (12,8))

    for i in N_values:
        x_ax = np.linspace(x_low,x_upp,int(i))
        V1 = np.zeros((int(i),))
        V1[np.abs(x_ax) < a] = -V0
        
        gs_energies.append(hamiltonian_spectrum(int(i),x_low,x_upp,V1)[0][0])

    data = np.column_stack(((x_upp-x_low)/N_values,-np.array(gs_energies)+exact_spectrum[0]))

    axs.scatter(data[:,0],data[:,1])
    # plt.yscale("log")
    axs.set_xscale("log")
    axs.set_xlabel(r"$\Delta x$")
    axs.set_ylabel(r"$E_{calculated} - E_{exact}$")

    plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.1error_scaling.png')
    np.savetxt('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/error_scaling.csv', data, delimiter=',', header='delta_x,energy_calculated - energy_exact ', comments='V0 = 10, x_lower = -5, x_upper = 5')


    plt.show()


    ##############################################################################################
    #####################         Sine potential         ##################################
    ##############################################################################################

    # # calculate spectrum of 
    # calculated_spectrum, eigvecs = hamiltonian_spectrum(N,x_low,x_upp,V2)
    # calculated_spectrum = calculated_spectrum[calculated_spectrum < V0]
    # print(calculated_spectrum)

    # # plot the results

    # fig,axs = plt.subplots(figsize = (12,8))

    # plot_bound_states(calculated_spectrum,axs,"k",x_ax,":")

    # axs.plot(x_ax,V2)
    # axs.set_xlabel("x [$1/q$]")
    # axs.set_ylabel("E [$e$]")

    # # plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.1potential_sin_bound_states_5.png')
    # # np.savetxt('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.1potential_sin_bound_states_5.csv', calculated_spectrum, delimiter=',', header='calculated_spectrum', comments='V0 = 1, x_lower = -5, x_upper = 5, N = 10, q = 1')
    # plt.legend()
    # plt.show()


    ##########################################################################
    ####################### V0 dependence  ###################################
    ##########################################################################

    # # calculate energy spectrum dependence on the potential strength
    # V0_change, energy_spectrum = potential_strength_dependence(10,100,V2,7)

    # # plot the results
    # fig,axs = plt.subplots(figsize = (12,8))

    # axs.plot(V0_change,energy_spectrum)
    # axs.plot(V0_change,V0_change, linestyle = ":", label = "bound state separation")
    # axs.set_xlabel(r"$V_0$ [e]")
    # axs.set_ylabel(r"energy spectrum [$e$]")
    # axs.set_ylim(0,5)
    # plt.legend()

    # # np.savetxt('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.1potential_sin_V0_5_dependence.csv', np.column_stack((V0_change, energy_spectrum)), delimiter=',', header='calculated_spectrum', comments='')
    # # plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.1potential_sin_V0_5_dependence.png')

    # plt.show()