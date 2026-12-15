# Theory

The model behind the environment, the baseline and the reward, and how much the reported numbers can be trusted.

## 1. Differential-drive kinematics

The robot has two driven wheels of radius $r = 0.04$ m, separated by $d = 0.22$ m. With wheel angular velocities $\omega_L, \omega_R$ and no slip, the body moves with forward speed $v$ and yaw rate $\omega$:

$$
v = \frac{r}{2}(\omega_R + \omega_L), \qquad \omega = \frac{r}{d}(\omega_R - \omega_L).
$$

The policy commands $(v, \omega)$, the same interface as a ROS `cmd_vel` message, and the environment inverts the relation:

$$
\omega_L = \frac{v - \omega d / 2}{r}, \qquad \omega_R = \frac{v + \omega d / 2}{r}.
$$

The pose $(x, y, \theta)$ then follows the unicycle model

$$
\dot x = v \cos\theta, \qquad \dot y = v \sin\theta, \qquad \dot\theta = \omega .
$$

The robot cannot move sideways: this nonholonomic constraint is why the heading appears in the goal bearing of the observation, and why turning in place is sometimes the only way out.

In the simulation the wheels are velocity-controlled with limited torque, so the commanded $(v, \omega)$ is reached with a lag. `tests/test_env.py` checks the kinematic relations exactly and the resulting motion within tolerances (about 1 m in 2 s at full speed, about 2 rad in 1 s at full yaw rate).

## 2. Observation

The 21 values are 16 range readings at angles $\alpha_i = -\pi + 2\pi i / 16$ in the robot frame, the goal in polar form $(\rho, \sin\beta, \cos\beta)$ and the current $(v, \omega)$. The bearing is given as sine and cosine so that the observation is continuous when the goal passes behind the robot. Absolute position is deliberately absent: the task is defined relative to the robot, so a policy trained in one arena layout sees nothing layout-specific.

## 3. The potential-field baseline and its failure

The baseline adds a unit attraction towards the goal and a repulsion from every range reading closer than $r_0 = 0.7$ m:

$$
F = \begin{pmatrix} \cos\beta \\ \sin\beta \end{pmatrix} - k \sum_{i:\ \rho_i < r_0} \frac{r_0 - \rho_i}{r_0} \begin{pmatrix} \cos\alpha_i \\ \sin\alpha_i \end{pmatrix}, \qquad k = 1.5 .
$$

It steers towards the direction $\phi = \operatorname{atan2}(F_y, F_x)$ and drives at a speed proportional to $\max(\cos\phi, 0)$, reduced when something is close in front.

$F$ is the negative gradient of a potential only in spirit, but it shares the defect of gradient descent on a potential: it stops wherever $F$ vanishes or points backwards. An obstacle between robot and goal produces a repulsion opposite to the attraction. Directly in front of it the two cancel in the forward direction, $\cos\phi \le 0$, and the robot stands still. Nothing in the controller changes over time, so it stays there.

That is what the evaluation shows: every baseline failure is a timeout, none is a collision, and the failure rate grows with the number of obstacles (6.5% with 4 to 6, 13.8% with 9 to 10).

## 4. Reward

$$
r_t = 8\,(\rho_{t-1} - \rho_t) - 0.005 - p_t + 10 \cdot \mathbb{1}[\text{goal}] - 10 \cdot \mathbb{1}[\text{collision}],
$$

where $\rho$ is the distance to the goal and $p_t \le 0.1$ is a penalty that grows linearly once the nearest reading is under 0.25 m.

The first term is a difference of the potential $\Phi = -8\rho$. Summed over an episode it telescopes to $8(\rho_0 - \rho_T)$: the total depends only on where the robot ends up, not on the path, so circling earns nothing. With discounting the telescoping is only approximate ($\gamma = 0.99$), but the term still gives a learning signal at every step instead of only at the goal.

The scale matters. A typical episode starts 1.5 to 5 m from the goal, so the progress term is worth 12 to 40, the same order as the terminal $\pm 10$. Colliding late therefore still costs less than never approaching, which may be one reason the trained policy accepts a small collision risk rather than stopping; this has not been tested by varying the penalty.

## 5. How certain the numbers are

Success rates are proportions of a few hundred trials. 95% Wilson score intervals:

| Set | Controller | Successes | Rate | 95% interval |
|---|---|---|---|---|
| Seeds 10,000 to 10,299 | Potential field | 269 / 300 | 89.7% | 85.7 to 92.6% |
| Seeds 10,000 to 10,299 | PPO | 299 / 300 | 99.7% | 98.1 to 99.9% |
| Seeds 0 to 299 | Potential field | 279 / 300 | 93.0% | 89.5 to 95.4% |
| Seeds 0 to 299 | PPO | 295 / 300 | 98.3% | 96.2 to 99.3% |
| Both | Potential field | 548 / 600 | 91.3% | 88.8 to 93.3% |
| Both | PPO | 594 / 600 | 99.0% | 97.8 to 99.5% |

The advantage of the learned policy in success rate is well outside the uncertainty. Its collision rate is 6 in 600, or 1.0% with an interval of 0.5 to 2.2%; the single collision in the first set (0.3%, interval 0.1 to 1.9%) was a lucky draw, which is why the second set was added.

The intervals describe one trained policy. A second training run with another seed would give a different policy, and that variation has not been measured.
