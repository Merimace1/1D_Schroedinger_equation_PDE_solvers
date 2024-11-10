import numpy as np
import matplotlib.pyplot as plt
from scipy import fft
from matplotlib.animation import FuncAnimation

plt.rcParams.update({'font.size': 25})
plt.rcParams['lines.linewidth'] = 1.5

def Hamiltonian_lattice_harmonic(N,t,V) -> np.matrix:
    
    #define off-diagonal elements
    off_array = -t * np.ones((N-1,),dtype = complex)

    #define diagonal elements
    diag_diag_array = V*(np.arange(N) - (N-1)/2)**2

    #create matrix
    tridiag_matrix = np.diag(diag_diag_array) + np.diag(off_array, k=-1) + np.diag(off_array, k=1)
    tridiag_matrix[0,N-1] = -t
    tridiag_matrix[N-1,0] = -t

    return tridiag_matrix


def solver_euler(initial_state,hamiltonian,max_iter,time_step,save_frequency) -> np.matrix:

	#determine size of the input state
	size = len(initial_state)

	#copy the initial state
	current_state = np.copy(initial_state)

	#initialize the returned matrix
	result = np.zeros((max_iter//save_frequency + 1,size),dtype = complex)
	
	#define evolution matrix
	time_evol_matrix = np.diag(np.ones((size,))) - 1j*time_step*hamiltonian

	for i in range(max_iter):
		current_state = time_evol_matrix@current_state
		if i%save_frequency == 0:
			result[i//save_frequency,:] = current_state
	result[-1,:] = current_state

	return result


def solver_crank_nicolson(initial_state,hamiltonian,max_iter,time_step,save_frequency) -> np.matrix:
	#determine size of the input state
	size = len(initial_state)

	#copy the initial state
	current_state = np.copy(initial_state)
	
	#initialize the returned matrix
	result = np.zeros((max_iter//save_frequency + 1,size),dtype = complex)

	#define evolution matrix
	time_evol_matrix = np.diag(np.ones((size,))) - 1j*time_step*hamiltonian + 1/2*time_step**2*hamiltonian@hamiltonian
	# forward_mat = np.diag(np.ones((N,))) + 1j*hamiltonian*dt/2
	# backward_mat = np.diag(np.ones((N,))) - 1j*hamiltonian*dt/2
	# time_evol_matrix = np.linalg.inv(forward_mat)@backward_mat


	for i in range(max_iter):
		current_state = time_evol_matrix@current_state
		# current_state = np.linalg.solve(forward_mat, np.dot(backward_mat,current_state))
		if i%save_frequency == 0:
			result[i//save_frequency,:] = current_state
	result[-1,:] = current_state

	return result		


def split_operator_evolution(initial_state,hamiltonian_position,hamiltonian_momemntum,max_iter,time_step,save_frequency) -> np.matrix:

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


def exact_solution(initial_state,hamiltonian,final_time):

	eigenvals, eigenvecs = np.linalg.eig(hamiltonian)
	evolution_operator = np.exp(-1j*eigenvals*final_time)

	final_state = np.dot(eigenvecs,evolution_operator*np.dot(eigenvecs.T,initial_state))

	return final_state


def squared_abs_value(x):
	return np.real(np.conjugate(x)*x)


def plot_animation(results):
	T,N = np.shape(results)

	x_values = np.arange(N)

	# Set up the figure and axis
	fig, ax = plt.subplots()
	line, = ax.plot(x_values, squared_abs_value(results[0,:]), color='b')

	# Function to update the y-data for each frame
	def update(frame):
	    line.set_ydata(squared_abs_value(results[frame,:]))  # Update y-data to the current row
	    return line,

	# Create the animation
	ani = FuncAnimation(fig, update, frames=range(T), blit=True)

	plt.plot(np.arange(N),((np.arange(N) - (N-1)/2)**2)*4/N**2)
	# Show the animation
	plt.show()

def compute_error(method,initial_state,dt,number_of_steps,hamiltonian,hamiltonian_position = None,hamiltonian_momemntum = None):
	
	if method == "Crank-Nicolson":
		computed = solver_crank_nicolson(initial_state,hamiltonian,number_of_steps,dt,number_of_steps)[-1,:]

	if method == "Euler":
		computed = solver_euler(initial_state,hamiltonian,number_of_steps,dt,number_of_steps)[-1,:]

	if method == "split-operator":
		computed = split_operator_evolution(initial_state,hamiltonian_position,hamiltonian_momemntum,number_of_steps,dt,number_of_steps)[-1,:]

	exact = exact_solution(initial_state,hamiltonian,dt*number_of_steps)

	error_sq = np.abs(computed - exact)
	# error_sq = computed - exact
	# error_sq = np.real(error_sq*np.conjugate(error_sq))
	# # error_sq = error_sq*np.conjugate(error_sq)

	return np.sum(error_sq)

N = 20
V = 2
t = 10
dt = 2e-4
T = 10000
freq = 500
final_time = T*dt

position_hamiltonian = V*(np.arange(N) - (N-1)/2)**2
momentum_hamiltonian = -t*2*np.cos(2*np.pi*np.arange(N)/N)
hamiltonian = Hamiltonian_lattice_harmonic(N,t,V)


init_state = np.zeros((N,),dtype = complex)
init_state[6] = 1

##################################################################################################
#############################   First part of the exercise   #####################################
##################################################################################################

# result = split_operator_evolution(init_state,position_hamiltonian,momentum_hamiltonian,T,dt,freq)
# result = solver_euler(init_state,hamiltonian,T,dt,freq)
# result = solver_crank_nicolson(init_state,hamiltonian,T,dt,freq)

# result = np.zeros((T//freq + 1,N),dtype = complex)
# for i in range((T//freq +1)):
# 	result[i,:] = exact_solution(init_state,hamiltonian,i*freq *dt)



# print(np.linalg.norm(result[0]))
# print(np.linalg.norm(result[-1,:]))


# # plot_animation(result)

# psi_squared = np.array([squared_abs_value(elem) for elem in result])

# fig, axs = plt.subplots(figsize = (12,8))

# im = axs.imshow(psi_squared, cmap='viridis', aspect='auto',origin = "lower",extent=[1, N, 0, T*dt])  # You can change 'viridis' to other colormaps
# cbar = fig.colorbar(im, ax=axs) 
# axs.set_xlabel(r"$|\Psi|^2$")
# axs.set_ylabel("time")
# # axs.set_title("time evolution fo a wave function")

# plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.4exact.png')
# np.savetxt('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.4exact.csv', psi_squared, delimiter=',', header='', comments='')

# plt.show()

##################################################################################################
#############################   First part of the exercise   #####################################
##################################################################################################


time_steps = np.linspace(dt,dt*1000,1000)
final_T = dt
errors_euler = []
errors_cn = []
errors_so = []

for time_step in time_steps:
	steps = 1
	errors_euler.append(compute_error("Euler",init_state,time_step,steps,hamiltonian))
	errors_cn.append(compute_error("Crank-Nicolson",init_state,time_step,steps,hamiltonian))
	errors_so.append(compute_error("split-operator",init_state,time_step,steps,hamiltonian,position_hamiltonian,momentum_hamiltonian))

fig,axs = plt.subplots(figsize = (12,8))

axs.plot(time_steps,errors_euler, label = 'euler')
axs.plot(time_steps,errors_cn, label = 'CN')
axs.plot(time_steps,errors_so, label = 'split operator')
axs.set_yscale("log")
plt.legend()

plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.4errors_anal.png')
np.savetxt('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.4errors_anal.csv', np.column_stack((errors_euler,errors_cn,errors_so)), delimiter=',', header='euler,cn,split_operator', comments='')

plt.show()

# fig,axs = plt.subplots(figsize = (12,8))

# axs.plot(time_steps**2,errors_euler,label = "euler")
# axs.set_xlabel(r"$(\Delta t)^2$")
# axs.set_ylabel(r"$|\Psi_{euler} - \Psi_{exact}|$")
# plt.legend()

# plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.4euler_scaling.png')

# plt.show()

# fig,axs = plt.subplots(figsize = (12,8))

# axs.plot(time_steps**3,errors_cn,label = "Crank-Nicolson")
# axs.set_xlabel(r"$(\Delta t)^3$")
# axs.set_ylabel(r"$|\Psi_{CN} - \Psi_{exact}|$")
# plt.legend()

# plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.4CN_scaling.png')

# plt.show()

# fig,axs = plt.subplots(figsize = (12,8))

# axs.plot(time_steps**3,errors_so, label = "Split operator")
# axs.set_xlabel(r"$(\Delta t)^3$")
# axs.set_ylabel(r"$|\Psi_{SO} - \Psi_{exact}|$")
# plt.legend()

# plt.savefig('/home/merlin/Documents/school/Goettingen/computationalPhys/problem1/figures/1.4so_scaling.png')

# plt.show()
