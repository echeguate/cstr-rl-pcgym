# Esquema de Configuraciones Declarativas (`configs/*.yaml`)

Siguiendo el apartado 7 de la rúbrica oficial, **ningún hiperparámetro se escribe a mano dentro del código Python**. Cada experimento carga un archivo YAML versionado en esta carpeta.

## Estructura estándar que usaremos a partir del Paso 1.2

```yaml
experiment_name: "double_dqn_base"
seeds:
  train: [42, 123, 256, 512, 1024]
  eval: [2026, 2027, 2028, 2029, 2030]

env:
  model: "cstr"
  nsteps: 100
  tsim: 25
  setpoint_first_half: 0.85
  setpoint_second_half: 0.90
  x0: [0.8, 330.0, 0.85]
  obs_low: [0.7, 300.0, 0.80]
  obs_high: [1.0, 350.0, 0.95]
  act_low: 295.0
  act_high: 302.0
  n_discrete_actions: 9
  obs_noise_std: 0.0

eval_protocol:
  episodes_per_seed: 20
  epsilon_eval: 0.0
```
