import numpy as np
import matplotlib.pyplot as plt
from scipy import fft
from matplotlib.animation import FuncAnimation
from scipy.optimize import curve_fit



# returns hamiltonian that performs time evolution
# N - number of lattice sites
# t - hopping terms
# V - potential strength
def Hamiltonian_lattice_harmonic(N:int,t:float,V:float) -> np.matrix:
    
    #define off-diagonal elements
    off_array = -t * np.ones((N-1,),dtype = complex)

    #define diagonal elements
    diag_diag_array = V*(np.arange(N) - (N-1)/2)**2

    #create matrix
    tridiag_matrix = np.diag(diag_diag_array) + np.diag(off_array, k=-1) + np.diag(off_array, k=1)
    tridiag_matrix[0,N-1] = -t
    tridiag_matrix[N-1,0] = -t

    return tridiag_matrix

# function that evolves initial state usin euler algo
# initial_state - vector that encode wave function at time step 0
# hamiltonian - hamiltonian that governs time evolution
# max_iter - how many time evolution steps to perform
# time_step - the small time increment by which we evolve at each time step
# save_frequency - how often are wavefunctions saved
def solver_euler(initial_state:np.array, hamiltonian:np.matrix, max_iter:int, time_step:float, save_frequency:int) -> np.matrix:
 
	#determine size of the input state
	size = len(initial_state)

	#copy the initial state
	current_state = np.copy(initial_state)

	#initialize the returned matrix
	result = np.zeros((max_iter//save_frequency + 1,size),dtype = complex)
	
	#define evolution matrix
	time_evol_matrix = np.diag(np.ones((size,))) - 1j*time_step*hamiltonian

	# perform time evolution
	for i in range(max_iter):
		current_state = time_evol_matrix@current_state
		if i%save_frequency == 0:
			result[i//save_frequency,:] = current_state
	result[-1,:] = current_state

	return result

# function that evolves initial state using CN algo
# initial_state - vector that encode wave function at time step 0
# hamiltonian - hamiltonian that governs time evolution
# max_iter - how many time evolution steps to perform
# time_step - the small time increment by which we evolve at each time step
# save_frequency - how often are wavefunctions saved
def solver_crank_nicolson(initial_state:np.array, hamiltonian:np.matrix, max_iter:int, time_step:float, save_frequency:int) -> np.matrix:
	#determine size of the input state
	size = len(initial_state)

	#copy the initial state
	current_state = np.copy(initial_state)
	
	#initialize the returned matrix
	result = np.zeros((max_iter//save_frequency + 1,size),dtype = complex)

	#define evolution matrix
	# time_evol_matrix = np.diag(np.ones((size,))) - 1j*time_step*hamiltonian + 1/2*time_step**2*hamiltonian@hamiltonian
	forward_mat = np.diag(np.ones((size,))) + 1j*hamiltonian*time_step/2
	backward_mat = np.diag(np.ones((size,))) - 1j*hamiltonian*time_step/2
	time_evol_matrix = np.linalg.inv(forward_mat)@backward_mat


	for i in range(max_iter):
		current_state = np.dot(time_evol_matrix,current_state)
		# current_state = np.linalg.solve(forward_mat, np.dot(backward_mat,current_state))
		if i%save_frequency == 0:
			result[i//save_frequency,:] = current_state
	result[-1,:] = current_state

	return result		

# function that evolves initial state using CN algo
# initial_state - vector that encode wave function at time step 0
# hamiltonian_position - vector that encodes diagonal elements of position representation hamiltonian
# hamiltonian_momentum - vector that encodes diagonal elements of momentum representation hamiltonian
# max_iter - how many time evolution steps to perform
# time_step - the small time increment by which we evolve at each time step
# save_frequency - how often are wavefunctions saved
def split_operator_evolution(initial_state:np.array, hamiltonian_position,hamiltonian_momemntum,max_iter,time_step,save_frequency) -> np.matrix:

	#determine size of the input state
	size = len(initial_state)

	#copy the initial state
	current_state = np.copy(initial_state)
	
	#initialize the returned matrix
	result = np.zeros((max_iter//save_frequency + 1,size),dtype = complex)

	#position evolution matrix
	position_time_evolution = np.exp(-1j*hamiltonian_position*time_step)

	#momentum evolution matrix
	momentum_time_evolution = np.exp(-1j*hamiltonian_momemntum*time_step)

	#performing time evolution
	current_state = np.exp(-1j*hamiltonian_position*time_step/2)*current_state
	for i in range(max_iter):
		current_state = fft.fft(current_state)
		current_state = momentum_time_evolution*current_state
		current_state = fft.ifft(current_state)
		current_state = position_time_evolution*current_state

		if i%save_frequency == 0:
			result[i//save_frequency,:] = current_state
	current_state = np.exp(1j*hamiltonian_position*time_step/2)*current_state
	result[-1,:] = current_state

	return result

# performs exact solution by explicitly evaluating the time evolution operator
# initial_state - vector that encode wave function at time step 0
# hamiltonian - hamiltonian that governs time evolution
# final_time - to what time do we want to evolve the state itno
def exact_solution(initial_state:np.array, hamiltonian:np.matrix, final_time:float):

	# get spectrum
	eigenvals, eigenvecs = np.linalg.eig(hamiltonian)
	# evaluate evolution operator in eigenbasis
	evolution_operator = np.exp(-1j*eigenvals*final_time)

	#time evolve
	final_state = np.dot(eigenvecs,evolution_operator*np.dot(eigenvecs.T,initial_state))

	return final_state

# return squared absolute value of an array
def squared_abs_value(x:np.array) -> np.array:
	return np.real(np.conjugate(x)*x)

# displays animation of the resulting matrix from solver methods
def plot_animation(results,fig,ax):
	T,N = np.shape(results)

	x_values = np.arange(N)

	# Set up the figure and axis
	
	line, = ax.plot(x_values, squared_abs_value(results[0,:]), color='b')

	# Function to update the y-data for each frame
	def update(frame):
		line.set_ydata(squared_abs_value(results[frame,:]))  # Update y-data to the current row
		return line,

	# Create the animation
	ani = FuncAnimation(fig, update, frames=range(T), blit=True)

	plt.show()

	
# computes the error of a given method
# initial_state - vector that encode wave function at time step 0
# number_of_steps - how many time evolution steps to perform
# dt - the small time increment by which we evolve at each time step
# hamiltonian - hamiltonian that governs time evolution
# hamiltonian_position - vector that encodes diagonal elements of position representation hamiltonian
# hamiltonian_momentum - vector that encodes diagonal elements of momentum representation hamiltonian
def compute_error(method:str,initial_state,dt:float,number_of_steps:int,hamiltonian,hamiltonian_position = None,hamiltonian_momemntum = None) -> float:
	
	if method == "Crank-Nicolson":
		computed = solver_crank_nicolson(initial_state,hamiltonian,number_of_steps,dt,number_of_steps)[-1,:]

	if method == "Euler":
		computed = solver_euler(initial_state,hamiltonian,number_of_steps,dt,number_of_steps)[-1,:]

	if method == "split-operator":
		computed = split_operator_evolution(initial_state,hamiltonian_position,hamiltonian_momemntum,number_of_steps,dt,number_of_steps)[-1,:]

	exact = exact_solution(initial_state,hamiltonian,dt*number_of_steps)

	error_sq = np.abs(computed - exact)

	return np.sum(error_sq)