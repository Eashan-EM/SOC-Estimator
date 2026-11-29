import tensorflow as tf
from tensorflow.keras.optimizers import Optimizer

class SWATS(tf.keras.optimizers.Optimizer):
    def __init__(self, learning_rate=1e-3, beta_1=0.9, beta_2=0.999, epsilon=1e-7, name="SWATS", **kwargs):
        super().__init__(learning_rate=learning_rate, name=name, **kwargs)
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.epsilon = epsilon

    def build(self, var_list):
        if getattr(self, "_built", False):
            return
        super().build(var_list)
        self._momentums = [self.add_variable_from_reference(reference_variable=v, name="momentum") for v in var_list]
        self._velocities = [self.add_variable_from_reference(reference_variable=v, name="velocity") for v in var_list]
        self.phase_sgd = self.add_variable(shape=(), dtype="bool", initializer="zeros", name="phase_sgd")
        self.sgd_lr = self.add_variable(shape=(), dtype="float32", initializer="zeros", name="sgd_lr")
        self.exp_avg_gamma = self.add_variable(shape=(), dtype="float32", initializer="zeros", name="exp_avg_gamma")

    def update_step(self, gradient, variable, learning_rate):
        lr = tf.cast(learning_rate, variable.dtype)
        idx = self._get_variable_index(variable)
        m = self._momentums[idx]
        v = self._velocities[idx]
        beta_1 = tf.cast(self.beta_1, variable.dtype)
        beta_2 = tf.cast(self.beta_2, variable.dtype)
        eps = tf.cast(self.epsilon, variable.dtype)
        step = tf.cast(self.iterations + 1, variable.dtype)

        m_new = beta_1 * m + (1.0 - beta_1) * gradient
        v_new = beta_2 * v + (1.0 - beta_2) * tf.square(gradient)
        self.assign(m, m_new)
        self.assign(v, v_new)

        m_hat = m_new / (1.0 - tf.pow(beta_1, step))
        v_hat = v_new / (1.0 - tf.pow(beta_2, step))

        p = -lr * m_hat / (tf.sqrt(v_hat) + eps)

        p_dot_g = tf.reduce_sum(-p * gradient)
        p_norm_sq = tf.reduce_sum(tf.square(p))

        gamma = tf.where(p_dot_g > 0, p_norm_sq / (p_dot_g + eps), 0.0)
        lam_prev = tf.cast(self.exp_avg_gamma, variable.dtype)
        lam = beta_2 * lam_prev + (1.0 - beta_2) * gamma
        self.assign(self.exp_avg_gamma, tf.cast(lam, "float32"))
        lam_hat = lam / (1.0 - tf.pow(beta_2, step))

        is_converged = tf.abs(lam_hat - gamma) < 1e-4
        should_switch = tf.logical_and(step > 20, is_converged)

        new_phase_sgd = tf.logical_or(self.phase_sgd, should_switch)
        new_sgd_lr = tf.where(tf.logical_and(should_switch, tf.logical_not(self.phase_sgd)), tf.cast(lam_hat, "float32"), self.sgd_lr)
        self.assign(self.phase_sgd, new_phase_sgd)
        self.assign(self.sgd_lr, new_sgd_lr)

        sgd_step_lr = tf.where(self.sgd_lr > 0, tf.cast(self.sgd_lr, variable.dtype), lr)
        sgd_p = -sgd_step_lr * (beta_1 * m + gradient)

        delta = tf.where(self.phase_sgd, sgd_p, p)
        self.assign_add(variable, delta)

    def get_config(self):
        config = super().get_config()
        config.update({
            "beta_1": self.beta_1,
            "beta_2": self.beta_2,
            "epsilon": self.epsilon,
        })
        return config
