import math

import numpy as np
import matplotlib.pyplot as plt

f = 4400
L = 3
v0 = 0
f0 = 22313819
m = 40000
escape_v = 5044.19

def v(t):
    return ((f*L)-(f*L*math.pow(math.e,-2*f0/(m*f*L)*t)))/2
times = np.linspace(0,17.097, 30)

data = [v(t) for t in times]
plt.plot(times, data)
plt.xlabel("Time")
plt.ylabel("Velocity")
print(data[-1])
plt.show()

