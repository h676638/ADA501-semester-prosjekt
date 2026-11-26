import math

import numpy as np
import matplotlib.pyplot as plt

f = 4400
L = 13
v0 = 0
f0 = 31000000
m = 45000

def v(t):
    return (f*L + (v0-f*L)*math.pow(math.e,-f0/(m*f*L)*t))/2

times = np.linspace(0,30, 30)

data = [v(t) for t in times]
plt.plot(times, data)
plt.show()