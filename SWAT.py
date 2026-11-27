import keras
from keras import ops


class SWATS(keras.optimizers.Optimizer):

  def __init__(
      self,
      learning_rate=1e-3,
      beta_1=0.9,
      beta_2=0.999,
      epsilon=1e-7,
      nesterov=False,
      weight_decay=None,
      name="SWATS",
      **kwargs,
  ):
    super().__init__(
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        name=name,
        **kwargs,
    )
    self.beta_1 = beta_1
    self.beta_2 = beta_2
    self.epsilon = epsilon
    self.nesterov = nesterov

  def build(self, var_list):
    super().build(var_list)
    if hasattr(self, "_built") and self._built:
      return
    self._built = True

    # Global state variables for SWATS switching logic
    self.phase_sgd = self.add_variable(
        shape=(), initializer="zeros", dtype="bool", name="phase_sgd"
    )
    self.sgd_lr = self.add_variable(
        shape=(), initializer="zeros", dtype="float32", name="sgd_lr"
    )
    self.exp_avg_gamma = self.add_variable(
        shape=(), initializer="zeros", dtype="float32", name="exp_avg_gamma"
    )

    # Per-variable momentums
    self._momentums = []
    self._velocities = []
    for var in var_list:
      self._momentums.append(
          self.add_variable_from_reference(
              reference_variable=var, name="momentum"
          )
      )
      self._velocities.append(
          self.add_variable_from_reference(
              reference_variable=var, name="velocity"
          )
      )

  def update_step(self, gradient, variable, learning_rate):
    idx = self._get_variable_index(variable)
    m = self._momentums[idx]
    v = self._velocities[idx]

    lr = ops.cast(learning_rate, variable.dtype)
    beta_1 = ops.cast(self.beta_1, variable.dtype)
    beta_2 = ops.cast(self.beta_2, variable.dtype)
    epsilon = ops.cast(self.epsilon, variable.dtype)
    step = ops.cast(self.iterations + 1, variable.dtype)

    # --- SGD Phase ---
    def apply_sgd():
      sgd_step_lr = ops.cast(self.sgd_lr, variable.dtype)
      # Update momentum buffer (reusing m)
      m_new = beta_1 * m + gradient
      self.assign(m, m_new)
      if self.nesterov:
        update = gradient + beta_1 * m_new
      else:
        update = m_new
      self.assign_sub(variable, sgd_step_lr * update)

    # --- Adam Phase + Trigger Check ---
    def apply_adam():
      m_new = beta_1 * m + (1.0 - beta_1) * gradient
      v_new = beta_2 * v + (1.0 - beta_2) * ops.square(gradient)
      self.assign(m, m_new)
      self.assign(v, v_new)

      m_hat = m_new / (1.0 - ops.power(beta_1, step))
      v_hat = v_new / (1.0 - ops.power(beta_2, step))

      # Adam step vector (p_k)
      p = -lr * m_hat / (ops.sqrt(v_hat) + epsilon)
      self.assign_add(variable, p)

      # Compute projection gamma_k = <p, p> / <-p, g>
      p_dot_g = ops.sum(-p * gradient)
      p_norm_sq = ops.sum(ops.square(p))

      def check_switch():
        gamma = p_norm_sq / (p_dot_g + epsilon)
        lam_prev = ops.cast(self.exp_avg_gamma, variable.dtype)
        lam = beta_2 * lam_prev + (1.0 - beta_2) * gamma
        self.assign(self.exp_avg_gamma, ops.cast(lam, "float32"))

        lam_hat = lam / (1.0 - ops.power(beta_2, step))
        # Trigger switch when moving average converges to current gamma
        is_converged = ops.abs(lam_hat - gamma) < 1e-5
        should_switch = ops.logical_and(step > 1, is_converged)

        def trigger():
          self.assign(self.sgd_lr, ops.cast(lam_hat, "float32"))
          self.assign(self.phase_sgd, True)

        ops.cond(should_switch, trigger, lambda: None)

      ops.cond(p_dot_g > 0, check_switch, lambda: None)

    ops.cond(self.phase_sgd, apply_sgd, apply_adam)

  def get_config(self):
    config = super().get_config()
    config.update({
        "beta_1": self.beta_1,
        "beta_2": self.beta_2,
        "epsilon": self.epsilon,
        "nesterov": self.nesterov,
    })
    return config
