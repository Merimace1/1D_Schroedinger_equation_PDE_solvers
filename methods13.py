import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse
import itertools
from scipy.sparse.linalg import eigsh
from methods1_1 import hamiltonian_spectrum
from methods1_1 import plot_bound_states
plt.rcParams['lines.linewidth'] = 2

def mat_elems(N,ket_index,a_terms):
    
    bra_index = ket_index
    factor = 1
    
    if (ket_index+ sum(a_terms)) >= N:
            return (-10,-10,-10)

    
    for term in a_terms[::-1]:
        if term == 1:
            factor = factor*np.sqrt(ket_index+1)
            ket_index += 1
        else:
            factor = factor*np.sqrt(ket_index)
            ket_index -= 1
            
        if (ket_index < 0):
            return (-10,-10,-10)
        
    return (bra_index,ket_index,factor)

def Hamiltonian(lamb,N,a_terms):

    alen = len(a_terms)
    
    i_index = np.zeros((alen*N + N,))
    j_index = np.zeros((alen*N + N,))
    vals = np.zeros((alen*N + N,))
    
    for i in range(len(a_terms)):
        for j in range(N):
            i_index[i*N+j], j_index[i*N+j], vals[i*N+j] = mat_elems(N,j,a_terms[i])
            vals[i*N+j] = lamb/4*vals[i*N+j]
    
    for i in range(N):
        i_index[alen*N+i] = i
        j_index[alen*N+i] = i
        vals[alen*N+i] = 0.5 + i
        
    mask = (i_index == -10) 
    i_index = i_index[~mask]
    j_index = j_index[~mask]
    vals = vals[~mask]
    
    return sparse.coo_matrix((vals, (i_index, j_index)), shape=(N, N))

def second_order_correc(lamb,n):
    first = lamb*0.75*(2*n**2+2*n+1)
    second = - lamb**2*(34*n**3+51*n**2+59*n+21)/8
    return first+second

def get_square_terms(a_combinations):
	a_terms = []
	for term in a_combinations:
	    for perm in set(itertools.permutations(term)):
	        a_terms.append(perm)
	return a_terms






lmb = 4
ener = []
tmp = [(1,1,1,1),(1,1,1,-1),(1,1,-1,-1),(1,-1,-1,-1),(-1,-1,-1,-1)]
a_terms = get_square_terms(tmp)
N = 30
beginning = 4

x = np.linspace(-5,5,10000)
potential = 1/2*x**2 + lmb*x**4
fd_spec = hamiltonian_spectrum(10000,-5,5,potential)[0][:3:]



for i in range(beginning,N+beginning):
    hamilton = Hamiltonian(lmb,i,a_terms)
    eigenvalues, eigenvectors = eigsh(hamilton, k=beginning-1, which='SM')
    ener.append(eigenvalues)

number_of_vectors = np.arange(N) + beginning
ener = np.matrix(ener)

# print(ener[:,0])

fig,axs = plt.subplots(figsize = (12,8))

for i in range(beginning-1):
	axs.plot(number_of_vectors,ener[:,i])

plot_bound_states(fd_spec,axs,"k",number_of_vectors,":",lab = "finite difference calculation")

axs.set_xlabel(r"N")
axs.set_ylabel("E [e]")
axs.set_yscale("log")
plt.legend()

data = np.column_stack((number_of_vectors,ener))

plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.3.png')
np.savetxt('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.3.csv', data, delimiter=',', header='N,1,2,3', comments='lmb = 4')

plt.show()