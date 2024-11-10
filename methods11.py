import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal
from scipy import optimize

plt.rcParams.update({'font.size': 25})
plt.rcParams['lines.linewidth'] = 4

def plot_bound_states(energy_spec,axs,color,x_ax,style,transparency = 1,lab = None):
   
    # Plot horizontal bars
    for i in range(len(energy_spec)-1):
        axs.hlines(energy_spec[i], x_ax[0], x_ax[-1], color=color,ls = style,alpha = transparency)

    axs.hlines(energy_spec[-1], x_ax[0], x_ax[-1], color=color, ls = style,alpha = transparency,label = lab)

def hamiltonian_spectrum(N,x_lower,x_upper,potential) -> tuple:
	delta_x = (x_upper - x_lower)/N

	diagonal = potential + np.ones((N,))/delta_x**2
	off_diag = -np.ones((N-1,))/(2*delta_x**2)

	energy_spectrum = eigh_tridiagonal(diagonal,off_diag,eigvals_only=False)


	return energy_spectrum


def exact_solution_well(V0,delta,visual = False) -> np.array:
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

def potential_strength_dependence(multiplication,number_of_points,potential,number_of_states):

	result = np.zeros((number_of_points,number_of_states))
	multiplicative_factor = np.linspace(1,multiplication,number_of_points)

	for i in range(len(multiplicative_factor)):
		calculated_spectrum = hamiltonian_spectrum(N,x_low,x_upp,multiplicative_factor[i]*V2)[0][:number_of_states]
		result[i,:] = calculated_spectrum

	return (multiplicative_factor,result)

if __name__ == "main":


    N = 1000
    a = 1
    x_low = -3*(np.pi/2+1)
    x_upp = 3*(np.pi/2+1)
    # x_low = -5
    # x_upp = 5
    V0 = 1
    q = 1 #5e-2

    x_ax = np.linspace(x_low,x_upp,N)
    V1 = np.zeros((N,))
    V1[np.abs(x_ax) < a] = -V0

    V2 = V0*np.sin(q*x_ax)**2

    ##############################################################################################
    #####################         Finite potential well         ##################################
    ##############################################################################################

    # exact_spectrum = exact_solution_well(V0,1e-3)
    # calculated_spectrum = hamiltonian_spectrum(N,x_low,x_upp,V1)[0][:len(exact_spectrum)]
    # # print(calculated_spectrum)
    # # print(exact_spectrum)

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
    #####################         Sine potential         ##################################
    ##############################################################################################

    # calculated_spectrum, eigvecs = hamiltonian_spectrum(N,x_low,x_upp,V2)
    # calculated_spectrum = calculated_spectrum[calculated_spectrum < V0]
    # print(calculated_spectrum)


    # fig,axs = plt.subplots(figsize = (12,8))

    # plot_bound_states(calculated_spectrum,axs,"k",x_ax,":")

    # axs.plot(x_ax,V2)
    # axs.set_xlabel("x [$1/q$]")
    # axs.set_ylabel("E [$e$]")

    # plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.1potential_sin_bound_states_5.png')
    # np.savetxt('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.1potential_sin_bound_states_5.csv', calculated_spectrum, delimiter=',', header='calculated_spectrum', comments='V0 = 1, x_lower = -5, x_upper = 5, N = 10, q = 1')
    # plt.legend()
    # plt.show()


    ##########################################################################
    ####################### V0 dependence  ###################################
    ##########################################################################

    V0_change, energy_spectrum = potential_strength_dependence(10,100,V2,7)


    fig,axs = plt.subplots(figsize = (12,8))

    axs.plot(V0_change,energy_spectrum)
    axs.plot(V0_change,V0_change, linestyle = ":", label = "bound state separation")
    axs.set_xlabel(r"$V_0$ [e]")
    axs.set_ylabel(r"energy spectrum [$e$]")
    axs.set_ylim(0,5)
    plt.legend()

    np.savetxt('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.1potential_sin_V0_5_dependence.csv', np.column_stack((V0_change, energy_spectrum)), delimiter=',', header='calculated_spectrum', comments='')
    plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.1potential_sin_V0_5_dependence.png')

    plt.show()