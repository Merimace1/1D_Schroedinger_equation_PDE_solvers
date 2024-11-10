import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize
import sys
sys.path.append('./')

from methods1_1 import exact_solution_well
from methods1_1 import plot_bound_states

plt.rcParams.update({'font.size': 25})
plt.rcParams['lines.linewidth'] = 4


def solve_well_xf(E,x_upper,x_lower,N,V0):
    
    x_axis = np.linspace(x_lower,x_upper,N)
    
    delta_x = (x_upper - x_lower)/(N-1)
    
    psi = np.zeros((N,))
    
    psi[0] = 0
    psi[1] = delta_x/1000
    
    V = -V0*np.ones((N,))
    V[np.abs(x_axis) > 1] = 0
        
    
    def g(i):
        return -2*(V[i]-E)
    
    for i in range(2,N):
        mult_factor = 1/(1+delta_x**2/12*g(i))
        psi[i] = mult_factor*(psi[i-1]*(2-10*delta_x**2/12*g(i-1)) - psi[i-2]*(1+delta_x**2/12*g(i-2)))

    return psi[-1]

def solve_well(E,x_upper,x_lower,N,V0):
    
    x_axis = np.linspace(x_lower,x_upper,N)
    
    delta_x = (x_upper - x_lower)/(N-1)
    
    psi = np.zeros((N,))
    
    psi[0] = 0
    psi[1] = delta_x
    
    V = -V0*np.ones((N,))
    V[np.abs(x_axis) > 1] = 0
        
    
    def g(i):
        return -2*(V[i]-E)
    
    for i in range(2,N):
        mult_factor = 1/(1+delta_x**2/12*g(i))
        psi[i] = mult_factor*(psi[i-1]*(2-10*delta_x**2/12*g(i-1)) - psi[i-2]*(1+delta_x**2/12*g(i-2)))

    return psi


def get_roots(xf_vector,E,x_upper,x_lower,N,V0):
	roots = []

	for i in range(1,len(xf_vector)):

		if xf_vector[i]*xf_vector[i-1] < 0:
			tmp = [E[i],E[i-1]]
			tmp.sort()

			lower,upper = tmp

			roots.append(optimize.brentq(solve_well_xf,lower,upper,args = (x_upper,x_lower,N,V0)))

	return roots


V0 = 10
N = 800
x_lower = -4
x_upper = 4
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

# fig,axs = plt.subplots(figsize = (12,8))

# axs.plot(E,psi_xf)
# axs.set_ylim(-100,100)
# axs.set_xlabel(r"E [$e$]")
# axs.set_ylabel(r"$\Psi(x_f)$ [$l$]")

# data = np.column_stack((E,psi_xf))

# plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.2_xf5_vary.png')
# np.savetxt('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.2_xf5_vary.csv', data, delimiter=',', header='energy,xf', comments='V0 = 10, x_lower = -4, x_upper = 5, N = 1000')

# plt.show()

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

fig,axs = plt.subplots(figsize = (12,8))

plot_bound_states(roots,axs,"k",x_ax,":",lab = "Eigenenergies")
wavefuncs = np.zeros((N,len(roots)))

for i in range(len(roots)):
	psi = solve_well(roots[i],x_upper,x_lower,N,V0)
	psi = psi/np.max(psi)
	norm = np.sum(psi**2)*dx
	psi = psi/norm
	wavefuncs[:,i] = psi
	axs.plot(x_ax,psi**2 + roots[i])

data = np.column_stack((x_ax,wavefuncs))

header_str = ""
for root in roots:
	header_str = header_str + str(root)



axs.plot(x_ax,potential)
axs.set_xlabel(r"x [$l$]")
axs.set_ylabel(r"E [$e$]")
plt.legend()

np.savetxt('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.2_wavefuncs.csv', data, delimiter=',', header='--,'+ header_str, comments='V0 = 10, x_lower = -4, x_upper = 4, N = 10')
plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.2_wavefuncs.png')


plt.show()

# print(roots)