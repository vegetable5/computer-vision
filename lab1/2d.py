import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

def get_hexagon(size):
    angles = np.linspace(0, 2*np.pi, 7)
    return np.array([size * np.cos(angles), size * np.sin(angles), np.ones(7)])

def get_transform(angle, dist):
    R = np.array([[np.cos(angle), -np.sin(angle), 0], 
                  [np.sin(angle), np.cos(angle), 0], 
                  [0, 0, 1]])
    T = np.array([[1, 0, dist * np.cos(angle/2)], 
                  [0, 1, dist * np.sin(angle/2)], 
                  [0, 0, 1]])
    return T @ R

CONFIG_2D = {
    'size': 2.5,
    'dist': 6.0,
    'speed': 5.0,
    'limit': 10,
    'color_fill': 'cyan',
    'color_line': 'blue',
    'color_traj': 'red'
}

fig, ax = plt.subplots(figsize=(7, 7))
ax.set_xlim(-CONFIG_2D['limit'], CONFIG_2D['limit'])
ax.set_ylim(-CONFIG_2D['limit'], CONFIG_2D['limit'])
ax.set_aspect('equal')
ax.grid(True)

hexagon = get_hexagon(CONFIG_2D['size'])
poly = plt.Polygon(hexagon[:2, :].T, closed=True, color=CONFIG_2D['color_fill'], alpha=0.4)
ax.add_patch(poly)

line, = ax.plot([], [], color=CONFIG_2D['color_line'], lw=2)
traj, = ax.plot([], [], color=CONFIG_2D['color_traj'], alpha=0.2, linestyle='-')

hx, hy = [], []

def update(frame, cfg, data):
    if frame == 0:
        hx.clear()
        hy.clear()
        
    angle = np.radians(frame * cfg['speed'])
    matrix = get_transform(angle, cfg['dist'])
    res = matrix @ data
    
    poly.set_xy(res[:2, :].T)
    line.set_data(res[0, :], res[1, :])
    
    hx.append(matrix[0, 2])
    hy.append(matrix[1, 2])
    traj.set_data(hx, hy)
    return line, poly, traj

ani = animation.FuncAnimation(fig, update, frames=360, interval=20, blit=True, 
                              fargs=(CONFIG_2D, hexagon))
plt.show()