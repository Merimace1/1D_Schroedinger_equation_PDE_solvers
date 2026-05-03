import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# This function takes iterable object "energy_spec" and plots it as a set of horizontal line
# axs - axes defined through matplotlib.pyplot.subplots 
# color - color of the lines
# x_ax - range over which the horizontal line is to be displayed

matplotlib.rcParams.update({'font.size': 18,"lines.linewidth" : 2})



def plot_bound_states(energy_spec,axs,color,x_ax,style,transparency = 1,lab = None) -> None:

    # Plot horizontal bars
    for i in range(len(energy_spec)-1):
        axs.hlines(energy_spec[i], x_ax[0], x_ax[-1], color=color,ls = style,alpha = transparency)

    #plot the last horizontal bar outside of the loop to add label
    axs.hlines(energy_spec[-1], x_ax[0], x_ax[-1], color=color, ls = style,alpha = transparency,label = lab)
