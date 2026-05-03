import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal
from scipy import optimize


# Calculates energy spectrum and eigenvectors of hamiltonian defined in the finite difference framework
# N - number of grid points
# x_lower - lower boundary of the discretized axis
# x_upper - upper boundary of the discretized axis
# potential - array of length N, which corresponds to the potential evaluated at N points evenly space beggining at x_lower till x_upper
def hamiltonian_spectrum_finite_elements(N:int,x_lower:float,x_upper:float,potential:np.array) -> tuple:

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

    roots.sort()

    if visual:
	    axs.set_ylim(0,np.sqrt(radius)+5)
	    axs.set_xlabel("$v$")
	    plt.legend()
	    plt.show()
    

    return np.array(roots)**2/2 - V0

