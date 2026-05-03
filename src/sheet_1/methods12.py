import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize


# uses Numerov`s algorithm to generate wavefunction
# E - energy of the wavefunction
# x_lower - lower boundary of the discretized axis
# x_upper - upper boundary of the discretized axis
# N - number of lattice points
# potential - potential evaluated at N points evenly space beggining at x_lower till x_upper
#outputs unnormalized wavefunction corresponding to energy E
def solve_Numerov(E:float,x_upper:float,x_lower:float,N:int,potential:np.array) -> np.array:
    
    
    # define step size
    delta_x = (x_upper - x_lower)/(N-1)
    
    # initialize wavefunction
    psi = np.zeros((N,))
    
    # initialize first two points of the wavefunction
    psi[0] = 0
    psi[1] = delta_x/100
    
        
    # define RHS 
    def g(i):
        return -2*(potential[i]-E)
    
    # iteratively solve for wavefunction with Numerov`s algorithm
    for i in range(2,N):
        mult_factor = 1/(1+delta_x**2/12*g(i))
        psi[i] = mult_factor*(psi[i-1]*(2-10*delta_x**2/12*g(i-1)) - psi[i-2]*(1+delta_x**2/12*g(i-2)))

    # returns wavefunction
    return psi



# calculates energy spectrum of the problem
# xf_vector - values of final point of the wavefunction given energy E (xf_vector should match with E)
# E - energy vector containing pre-defined energy net
# x_lower - lower boundary of the discretized axis
# x_upper - upper boundary of the discretized axis
# N -number of points used in Numerov`s algorithm
# potential - potential evaluated at N points evenly space beggining at x_lower till x_upper
def get_roots(xf_vector:np.array,E:np.array,x_upper:float,x_lower:float,N:int,potential:np.array) -> list:


    def solve_Numerov(E, x_upper, x_lower, N, potential):
        # define step size
        delta_x = (x_upper - x_lower)/(N-1)
        
        # initialize wavefunction
        psi = np.zeros((N,))
        
        # initialize first two points of the wavefunction
        psi[0] = 0
        psi[1] = delta_x/100
        
            
        # define RHS 
        def g(i):
            return -2*(potential[i]-E)
        
        # iteratively solve for wavefunction with Numerov`s algorithm
        for i in range(2,N):
            mult_factor = 1/(1+delta_x**2/12*g(i))
            psi[i] = mult_factor*(psi[i-1]*(2-10*delta_x**2/12*g(i-1)) - psi[i-2]*(1+delta_x**2/12*g(i-2)))

        # returns wavefunction
        return psi[-1]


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
    		roots.append(optimize.brentq(solve_Numerov,lower,upper,args = (x_upper,x_lower,N,potential)))

    return roots
