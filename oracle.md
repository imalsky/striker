# oracle.md — what the Striker work must achieve

Goal: one clean inverse-model API in striker for 3D transmission and 3D emission spectra of GCM atmospheres, fast
enough for retrievals, with shared code where the physics is shared.

## Success (each measurable)

1. `Transmission3D` and `Emission3D` run under `jit`, `vmap` and `lax.map`, in SI units (pressure in Pa).
2. Each agrees with striker's forward model on the same atmosphere, within the tolerances of the retrieval-against-
   forward tests.
3. Reverse-mode gradients are finite and match finite differences in those tests.
4. Speed, HAT-P-32b clear (48 x 96 x 60 cells, 31783 wavelengths, float32, one RTX 6000 Ada), the models timed
   in turn in one process on idle cores:
   - an `Emission3D` call is no more than 10 % slower than the forward `EmissionModel`;
   - the gradient of each model fits on one 48 GB GPU.
5. The full CPU and GPU test suites pass, and a clean-up leaves all saved outputs bitwise unchanged.

## Failure

Any of the above not met.
