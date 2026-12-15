# Design notes

Why the environment is built the way it is, and what went wrong on the way.

## 1. From teleoperation to a learned policy

The starting point was a course sample in which a differential-drive robot is driven from the keyboard: key presses become `/cmd_vel` messages, and the simulator turns them into wheel motion. The project keeps that interface and replaces the person. The policy outputs the same $(v, \omega)$ pair, so everything downstream of `cmd_vel` is unchanged in spirit, and the comparison "who decides the command" is clean.

ROS and Gazebo were dropped in favour of a single-process MuJoCo environment. Training needs millions of steps, and stepping the physics inside the Python process runs faster than real time on a laptop.

## 2. One model, obstacles moved instead of rebuilt

Compiling a MuJoCo model is slow compared with a simulation step, and the obstacle layout changes at every reset. The model therefore contains all ten obstacles permanently, as mocap bodies. A reset moves the ones in use into the arena and parks the rest 50 m away. No recompilation happens after start-up.

## 3. Range sensing

The sixteen range readings come from ray casts in the horizontal plane. The rays ignore the robot's own body and only see walls and obstacles, which are tagged with a geometry group. The rays start just outside the chassis, so a reading is the clearance from the body rather than the distance from the centre.

Sixteen rays over 360° are coarse: at 2 m the gap between neighbouring rays is 0.78 m, wider than most obstacles. The policy sees small obstacles only when they are close. This is a deliberate simplification that keeps the observation small, and a likely contributor to the collisions that do occur.

## 4. The casters that steered the robot

The first version of the robot did not move as the kinematics predicted. The two caster balls had ordinary friction, so they dragged on the floor and fought the wheels. Real casters swivel; a fixed sphere does not. Making the caster contacts frictionless, and giving that setting priority over the floor's friction, fixed it. The forward and rotation checks in `tests/test_env.py` guard against a regression.

## 5. Layouts with room to pass

Obstacles are placed at least 0.35 m apart, measured between their enclosing circles, and clear of the start and the goal. The robot is 0.24 m wide, so it fits between any two obstacles, and a timeout reflects the controller rather than a blocked passage. The goal is at least 1.5 m from the start so that no episode is trivially short.

## 6. A baseline that is honest but not strong

The potential-field controller was chosen because it uses exactly the same inputs as the policy and nothing else: no map, no memory, no planning. Its failure mode, standing still in front of an obstacle, is the textbook one ([theory.md](theory.md), Section 3). A planner with a map would do better, and the README says so. The comparison shows what learning adds over a reactive rule on the same sensors, not that learning beats classical navigation.

## 7. The second evaluation set

The original evaluation gave the learned policy one collision in 300 episodes. While writing a usage example for the README, the first two seeds tried both ended in collisions. That was unlikely under a 0.3% rate, so a second set of 300 layouts was run: five collisions.

The pooled estimate is 1.0% (interval 0.5 to 2.2%). The first number was not wrong, only too small a sample to pin down a rare event, and quoting it alone would have been misleading. Both sets are now reported.

## 8. What the policy trades away

The baseline never collides and sometimes gets stuck; the learned policy never gets stuck and sometimes collides. Which is preferable depends on the application. For a real robot a collision is usually worse than a timeout, and nothing in this system prevents one: there is no safety layer under the policy. The later project in this series, [pai2-peg-in-hole](https://github.com/takayukishibuya/pai2-peg-in-hole), takes the opposite approach and puts a controller with a guaranteed force bound underneath the learned part.
