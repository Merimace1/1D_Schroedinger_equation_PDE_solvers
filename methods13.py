import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse
import itertools
from scipy.sparse.linalg import eigsh
from methods11 import hamiltonian_spectrum
from methods11 import plot_bound_states


plt.rcParams['lines.linewidth'] = 2

# function that evaluates matrix elements
# N - number of basis states included
# ket_index - index of the matrix
# a_terms - combination of ladder operators, e.g. (1,1,-1) represents a*a*a^{\dag}, where a and a^{\dag} are anihliation and creation operators, respectively
def mat_elems(N:int,ket_index:int,a_terms:list):
    
    # copy index
    bra_index = ket_index
    # multiplicative factor
    factor = 1
    
    # filter out terms that go outside of the Hilbert space
    if (ket_index+ sum(a_terms)) >= N:
            return (-10,-10,-10)

    # evaluate action of ladder operators on the states
    for term in a_terms[::-1]:
        if term == 1:
            factor = factor*np.sqrt(ket_index+1)
            ket_index += 1
        else:
            factor = factor*np.sqrt(ket_index)
            ket_index -= 1
        
        # make sure that anihilation operators anihilates ground state
        if (ket_index < 0):
            return (-10,-10,-10)
        
    return (bra_index,ket_index,factor)

# construct matrix
# lamb - strength of the quatric potential
# N - size of the basis
# a_terms - all ordered terms one wants to evaluate, e.g. (1,1,-1) represents a*a*a^{\dag}, where a and a^{\dag} are anihliation and creation operators, respectively
def Hamiltonian(lamb:float,N:int,a_terms:list):

    alen = len(a_terms)
    
    # define indices and values for sparse matrix representation
    i_index = np.zeros((alen*N + N,))
    j_index = np.zeros((alen*N + N,))
    vals = np.zeros((alen*N + N,))
    
    #evaluate all a_terms
    for i in range(len(a_terms)):
        for j in range(N):
            i_index[i*N+j], j_index[i*N+j], vals[i*N+j] = mat_elems(N,j,a_terms[i])
            vals[i*N+j] = lamb/4*vals[i*N+j]
    
    # diagonal terms
    for i in range(N):
        i_index[alen*N+i] = i
        j_index[alen*N+i] = i
        vals[alen*N+i] = 0.5 + i
    
    # remove anihilated states
    mask = (i_index == -10) 
    i_index = i_index[~mask]
    j_index = j_index[~mask]
    vals = vals[~mask]
    

    return sparse.coo_matrix((vals, (i_index, j_index)), shape=(N, N))

# anayltic result of second order correction
def second_order_correc(lamb,n):
    first = lamb*0.75*(2*n**2+2*n+1)
    second = - lamb**2*(34*n**3+51*n**2+59*n+21)/8
    return first+second

# performs permutations of tuples
def get_square_terms(a_combinations):
	a_terms = []
	for term in a_combinations:
	    for perm in set(itertools.permutations(term)):
	        a_terms.append(perm)
	return a_terms



if __name__ == "__main__":

    # define parameters
    lmb = 4
    ener = []
    tmp = [(1,1,1,1),(1,1,1,-1),(1,1,-1,-1),(1,-1,-1,-1),(-1,-1,-1,-1)]
    a_terms = get_square_terms(tmp)
    N = 30
    beginning = 4

    # perform finite difference calculation to compare to the variational approach
    x = np.linspace(-5,5,10000)
    potential = 1/2*x**2 + lmb*x**4
    fd_spec = hamiltonian_spectrum(10000,-5,5,potential)[0][:3:]


    # iteratively increase basis size and save energy spectrum
    for i in range(beginning,N+beginning):
        hamilton = Hamiltonian(lmb,i,a_terms)
        eigenvalues, eigenvectors = eigsh(hamilton, k=beginning-1, which='SM')
        ener.append(eigenvalues)

    number_of_vectors = np.arange(N) + beginning
    ener = np.matrix(ener)

    
    # plot results
    fig,axs = plt.subplots(figsize = (12,8))

    for i in range(beginning-1):
    	axs.plot(number_of_vectors,ener[:,i])

    plot_bound_states(fd_spec,axs,"k",number_of_vectors,":",lab = "finite difference calculation")

    axs.set_xlabel(r"N")
    axs.set_ylabel("E [e]")
    axs.set_yscale("log")
    plt.legend()

    data = np.column_stack((number_of_vectors,ener))

    # plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.3.png')
    # np.savetxt('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.3.csv', data, delimiter=',', header='N,1,2,3', comments='lmb = 4')

    plt.show()