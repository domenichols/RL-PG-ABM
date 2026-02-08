import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

#Hyperparameter
episodes = 150  # Only run for 150 frames
eplength = 20
alpha = 0.1
noise = 4.5
noisedecay = 0.03

#Environment
bounds = (-3, 3)
def groundheight(x, y): #Creates hills in corners
    z1 = 3.0 * np.exp(-((x + 3) ** 2 + (y - 3) ** 2) / 2.9)
    z2 = 2 * np.exp(-((x - 3) ** 2 + (y - 3) ** 2) / 2.8)
    z3 = 2 * np.exp(-((x - 3) ** 2 + (y + 3) ** 2) / 1)
    z4 = 0.5 * np.exp(-((x + 3) ** 2 + (y + 3) ** 2) / 5)
    return z1 + z2 + z3 + z4
xgrid = np.linspace(bounds[0], bounds[1], 60)
ygrid = np.linspace(bounds[0], bounds[1], 60)
X, Y = np.meshgrid(xgrid, ygrid)
Z = groundheight(X, Y)

#Initialisation
policy = np.zeros((eplength, 2))
startpos = np.array([0.0, 0.0])
baseline = 0.0

#Visualisation
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(X, Y, Z, cmap='gist_earth', alpha=0.4, edgecolor='none')
explorationline, = ax.plot([], [], [], linewidth=2, linestyle='--', zorder=10)
meanline, = ax.plot([], [], [], color='black', linewidth=3, label='Mean Policy', zorder=20)
ax.set_xlim(bounds)
ax.set_ylim(bounds)
ax.set_zlim(0, 4)
ax.legend(loc='upper left')

#Baseline frame update
def update(frame):
    global policy, noise, baseline
    #Random noise sample vector
    noise_seq = np.random.normal(0, noise, size=(eplength, 2))
    #Add current position to path history
    path = []
    currpos = startpos.copy()
    totalreward = 0
    prevz = groundheight(*currpos)
    path.append((*currpos, prevz))

    #New path
    for t in range(eplength):
        action = policy[t] + noise_seq[t] #New path = Current policy + Noise
        steplen = np.linalg.norm(action)
        #Limits maximum action size
        if steplen > 0.4:
            action = (action / steplen) * 0.4
        #Updates position
        currpos = np.clip(currpos + action, bounds[0], bounds[1])
        currz = groundheight(*currpos)
        #Reward feedback
        r = (currz - prevz) - (0.01 * np.linalg.norm(action)) #Difference between heights and length penalty
        totalreward += r
        prevz = currz
        path.append((*currpos, currz + 0.05))
    path = np.array(path)

    #Baseline calculation
    if frame == 0: baseline = totalreward #First baseline = First (random) run
    advantage = totalreward - baseline #Calculate Advantage term = Reward - Baseline
    baseline = 0.95 * baseline + 0.05 * totalreward #Update baseline as weighted sum of baseline and reward

    #Policy and noise update
    policy += alpha * (advantage * noise_seq)
    noise = max(0.1, noise - noisedecay)

    #Visualisation
    col = 'green' if advantage > 0 else 'red'
    explorationline.set_data(path[:, 0], path[:, 1])
    explorationline.set_3d_properties(path[:, 2])
    explorationline.set_color(col)

    #Current 'optimal' run calculation (black line)
    meanpath = []
    meancurr = startpos.copy()
    meanpath.append((*meancurr, groundheight(*meancurr)))
    for t in range(eplength):
        meanaction = policy[t]
        meanlen = np.linalg.norm(meanaction)
        if meanlen > 0.4: meanaction = (meanaction / meanlen) * 0.4
        meancurr = np.clip(meancurr + meanaction, bounds[0], bounds[1])
        meanpath.append((*meancurr, groundheight(*meancurr) + 0.1))
    meanpath = np.array(meanpath)

    #Visualisation
    meanline.set_data(meanpath[:, 0], meanpath[:, 1])
    meanline.set_3d_properties(meanpath[:, 2])
    ax.set_title(f"Episode: {frame + 1}")

    return explorationline, meanline

#Produces animation
anim = FuncAnimation(fig, update, frames=episodes, interval=50, blit=False, repeat=False)
plt.show()