import numpy as np
import matplotlib.pyplot as plt

from methods11 import hamiltonian_spectrum
from methods11 import plot_bound_states


# parameters
N = 2000
V0 = -18

potential = np.zeros((N,))

potential[2*N//8:3*N//8] = V0
potential[5*N//8:6*N//8] = V0

x_lower = -5
x_upper = 5

spec, eigenstates = hamiltonian_spectrum(N,x_lower,x_upper,potential)

print(spec)

x_ax = np.linspace(x_lower,x_upper,N)

fig, axs = plt.subplots(figsize = (15,7))

axs.plot(x_ax,potential,"k")
plot_bound_states(spec,axs,"red",x_ax,":")

axs.plot(x_ax,eigenstates[:,0]/np.max(eigenstates[:,0])  + spec[0], linewidth = 1, color = "blue")
axs.plot(x_ax,eigenstates[:,2]/np.max(eigenstates[:,2])  + spec[2], linewidth = 1, color = "blue")


print(eigenstates[0,:])


axs.set_ylim(V0,0.1)
axs.set_ylabel('E [arb. unit]')
axs.set_xlabel('x [arb. unit]')


plt.show()