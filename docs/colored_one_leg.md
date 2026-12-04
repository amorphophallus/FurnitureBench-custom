# Colored one-leg assembly

Create the simulation with an explicit target color before the episode starts:

```python
import furniture_bench
from furniture_bench.envs.furniture_sim_env import FurnitureSimEnv

env = FurnitureSimEnv(
    furniture="colored_one_leg",
    target_color="red",  # red, yellow, blue, or green; required
    num_envs=1,
    randomness="low",
    headless=True,
)
obs = env.reset()
metadata = env.furnitures[0].task_metadata()
print(metadata)
```

Colors identify physical parts: red = part 1, yellow = part 2, blue = part 3,
green = part 4. On each normal reset, a random permutation assigns those four
identities to the original square-table reset slots 1–4. Slot numbers refer to
the original leg reset positions, not an assumed left-to-right camera ordering.
The selected randomness level then applies its usual pose perturbations. Set
`numpy.random.seed` before creation/reset for reproducible permutations. Each
vectorized environment has its own mapping in `env.furnitures[i]`.

`target_color` is fixed at construction and survives resets. The reward and
completion predicate only consider `(tabletop, requested_color_part)`; inserting
another color does not complete the task. Any of the four original valid sockets
can satisfy the geometric assembly check, as in `one_leg`. Position and tilt
tolerances are inherited unchanged. The standard success flag is latched and
does not certify a physically bottomed-out thread or a number of revolutions;
controllers that need full seating should keep stepping, inspect the actual
relative geometry and images, then validate after releasing the gripper.

The four URDFs under `assets/furniture/urdf/colored_one_leg/` define the visual
colors and reuse the original collision meshes, dimensions, and dynamics.
No camera pixels are painted to make the objects appear colored.
All four legs use the 512-resolution SDF collision mode used by the original
`one_leg` target leg, so any selected color has detailed thread contact.

This entry point is for simulation. Existing checkpoint evaluators, real-robot
collection, and production dataset annotation pipelines are not automatically
extended by registering the task. Save `task_metadata()` with diagnostic runs.

Tests (in the configured FurnitureBench environment):

```bash
python -m unittest discover -s tests -p test_colored_one_leg.py
```
