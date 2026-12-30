import numpy as np


def mapping_period(ori_angle, angle_range) -> np.ndarray:
    lower, upper = angle_range
    period = upper - lower
    res_angle = ori_angle % period
    if res_angle > upper:
        res_angle = res_angle - period
    return res_angle


def inverted_pendulum_dynamics(state, action, control_dt):
    cart_position, cart_velocity, pole_angle, pole_angular_velocity = state
    force = action[0]
    
    gravity = 9.81  # [m/s^2]
        
    cart_mass = 1.0  # [kg]
    pole_mass = 0.1  # [kg]
    pole_length = 1.0  # [s]

    total_mass = cart_mass + pole_mass
    pole_half_length = pole_length / 2  # [m] # actually half the pole's length
    pole_mass_half_length = pole_mass * pole_half_length
    
    dt = 0.001  # [s] # = 1[ms]
    for _ in range(int(control_dt / dt)):
        temp = (force + pole_mass_half_length * pole_angular_velocity**2 * np.sin(pole_angle)) / total_mass
        pole_angular_acceleration = (gravity * np.sin(pole_angle) - np.cos(pole_angle) * temp) / (pole_half_length * (4.0 / 3.0 - pole_mass * np.cos(pole_angle)**2 / total_mass))
        cart_acceleration         = temp - pole_mass_half_length * pole_angular_acceleration * np.cos(pole_angle) / total_mass

        # pole_angular_acceleration -= 0.2 * pole_angular_velocity
        # cart_acceleration         -= 0.1 * cart_velocity

        pole_angular_velocity += dt * pole_angular_acceleration
        cart_velocity         += dt * cart_acceleration

        pole_angle    += dt * pole_angular_velocity
        cart_position += dt * cart_velocity

    return np.array([cart_position, cart_velocity, pole_angle, pole_angular_velocity])


class InvertedPendulumSimulator(object):
    def __init__(self, cart_mass:float=1.0, pole_mass:float=0.1, pole_length:float=1.0, cart_friction:float=0.1, pole_friction:float=0.2, is_limited_pole_angle_range:bool=True, **kwargs):
        self.__dict__.update(kwargs)

        self.gravity = 9.81  # [m/s^2]
        
        self.cart_mass = cart_mass  # [kg]
        self.pole_mass = pole_mass  # [kg]
        
        self.pole_length = pole_length
        self.pole_half_length = self.pole_length / 2.0  # [m] # actually half the pole's length

        self.total_mass = self.cart_mass + self.pole_mass
        self.pole_mass_half_length = self.pole_mass * self.pole_half_length

        self.cart_friction = cart_friction  # []
        self.pole_friction = pole_friction  # []

        self.is_limited_pole_angle_range = is_limited_pole_angle_range
        
        self.dt = 0.001  # [s] # = 1[ms]
    
    @property
    def is_crashed(self) -> bool:
        return False

    def reset(self, cart_position:float=0.0, cart_velocity:float=0.0, pole_angle:float=0.0, pole_angular_velocity:float=0.0):
        self.time = 0.0

        self.cart_position = cart_position  # [m]
        self.cart_velocity = cart_velocity  # [m/s]
        
        self.pole_angle            = pole_angle  # [rad]
        self.pole_angular_velocity = pole_angular_velocity  # [rad/s]

        return True

    def step(self, command:np.ndarray):
        self.time += self.dt

        force = command[0]  # [N]

        # For the interested reader: https://coneural.org/florian/papers/05_cart_pole.pdf
        temp = (force + self.pole_mass_half_length * self.pole_angular_velocity**2 * np.sin(self.pole_angle)) / self.total_mass
        pole_angular_acceleration = (self.gravity * np.sin(self.pole_angle) - np.cos(self.pole_angle) * temp) / (self.pole_half_length * (4.0 / 3.0 - self.pole_mass * np.cos(self.pole_angle)**2 / self.total_mass))
        cart_acceleration         = temp - self.pole_mass_half_length * pole_angular_acceleration * np.cos(self.pole_angle) / self.total_mass

        pole_angular_acceleration -= self.pole_friction * self.pole_angular_velocity
        cart_acceleration         -= self.cart_friction * self.cart_velocity

        self.pole_angular_velocity += self.dt * pole_angular_acceleration
        self.cart_velocity         += self.dt * cart_acceleration

        self.pole_angle    += self.dt * self.pole_angular_velocity
        self.cart_position += self.dt * self.cart_velocity

        if self.is_limited_pole_angle_range:
            self.pole_angle = mapping_period(self.pole_angle, [-np.pi, np.pi])

        return True
    
    def save_jpg_data(self):
        pass
