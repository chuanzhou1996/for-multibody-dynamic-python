import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from matplotlib.animation import FuncAnimation

# 参数（SI单位）
m1, m2 = 1.0, 1.0       # 两杆末端集中质量，kg
l1, l2 = 1.0, 1.0       # 杆长，m
g = 9.81                # 重力加速度，m/s^2

def dynamics(t, y):
    """
    状态 y = [theta1, theta2, omega1, omega2]
    角度以竖直向下方向为零，逆时针为正。
    """
    theta1, theta2, omega1, omega2 = y
    delta = theta1 - theta2

    # 双摆质量矩阵 M(q)
    M11 = (m1 + m2) * l1**2
    M12 = m2 * l1 * l2 * np.cos(delta)
    M22 = m2 * l2**2
    M = np.array([[M11, M12],
                  [M12, M22]])

    # C(q, qdot) + G(q) 项
    rhs1 = (
        -m2 * l1 * l2 * np.sin(delta) * omega2**2
        - (m1 + m2) * g * l1 * np.sin(theta1)
    )
    rhs2 = (
        m2 * l1 * l2 * np.sin(delta) * omega1**2
        - m2 * g * l2 * np.sin(theta2)
    )

    alpha1, alpha2 = np.linalg.solve(M, [rhs1, rhs2])
    return [omega1, omega2, alpha1, alpha2]

# 初始状态：两杆初始角度与角速度
y0 = [np.deg2rad(120), np.deg2rad(-10), 0.0, 0.0]
t_eval = np.linspace(0, 10, 2001)

sol = solve_ivp(
    dynamics,
    (t_eval[0], t_eval[-1]),
    y0,
    t_eval=t_eval,
    rtol=1e-9,
    atol=1e-9
)

if not sol.success:
    raise RuntimeError(sol.message)

theta1, theta2 = sol.y[0], sol.y[1]

# 由角度计算各杆端点坐标
x1 = l1 * np.sin(theta1)
y1 = -l1 * np.cos(theta1)
x2 = x1 + l2 * np.sin(theta2)
y2 = y1 - l2 * np.cos(theta2)

# 绘制动画
fig, ax = plt.subplots()
ax.set_aspect("equal")
ax.set_xlim(-2.2, 2.2)
ax.set_ylim(-2.2, 2.2)
ax.grid(True)

rod, = ax.plot([], [], "o-", lw=3)
trace, = ax.plot([], [], "-", lw=1, alpha=0.5)
trail_x, trail_y = [], []

def update(frame):
    rod.set_data([0, x1[frame], x2[frame]],
                 [0, y1[frame], y2[frame]])
    trail_x.append(x2[frame])
    trail_y.append(y2[frame])
    trace.set_data(trail_x, trail_y)
    return rod, trace

ani = FuncAnimation(
    fig, update, frames=len(t_eval),
    interval=5, blit=True
)

plt.show()
