# Hydrogen Combustion Chamber Wall Thermal–Stress Simulator for Sustainable Aerospace Propulsion

## Background: Hydrogen Propulsion & Decarbonised Aviation
Hydrogen-fueled propulsion is a leading candidate for decarbonising aviation, offering zero-carbon emissions at the point of use. However, hydrogen combustion produces extremely high flame temperatures (2800–3500 K), imposing severe thermal and mechanical loads on engine components, especially the combustion chamber wall. Advanced materials and cooling strategies are essential for safe, efficient, and sustainable operation.

## Mathematical Model: 1D Transient Heat Conduction
We solve the transient 1D heat conduction equation with temperature-dependent properties:

$$
\frac{\partial T}{\partial t} = \alpha(T) \frac{\partial^2 T}{\partial x^2}
$$

where $\alpha(T) = \frac{k(T)}{\rho c_p(T)}$ is the thermal diffusivity, $k$ is thermal conductivity, $\rho$ is density, and $c_p$ is specific heat. The wall is exposed to a Dirichlet boundary (flame) at the inner surface and convective cooling at the outer surface.

### Boundary Conditions
- **Inner wall ($x=0$):** $T = T_{flame}$ (Dirichlet)
- **Outer wall ($x=L$):** $-k \frac{dT}{dx} = h (T_{surface} - T_{coolant})$ (Convective, implemented via ghost node)

## Numerical Scheme: Crank–Nicolson
- **Spatial discretization:** 1D finite difference, uniform grid (default 200 nodes)
- **Time integration:** Crank–Nicolson implicit scheme (unconditionally stable)
- **Material properties:** Fully temperature-dependent

## Thermal Stress Model
Assuming a constrained wall, the thermal stress is:

$$
\sigma = \frac{E \alpha_{th} (T - T_{ref})}{1 - \nu}
$$

where $E$ is Young’s modulus, $\alpha_{th}$ is thermal expansion coefficient, $\nu$ is Poisson’s ratio, and $T_{ref}$ is the reference temperature. Stress is capped at the material’s yield strength.

## Materials Implemented
- **Aluminum Alloy:** High conductivity, moderate strength, lower melting point
- **Inconel:** High temperature resistance, lower conductivity, high strength
- **Carbon Composite:** Low density, effective isotropic conductivity, high strength

## Outputs
- Temperature vs thickness (snapshots)
- Temperature evolution (animation-ready)
- Surface temperature vs time
- Heat flux vs time
- Thermal stress distribution
- Max stress vs time
- Material comparison plots

## ML Surrogate Model
A neural network surrogate (3 hidden layers, ReLU, MSE loss, 300 epochs) is trained on simulation data to predict maximum wall temperature and stress for varying flame temperature, cooling, thickness, and material. Performance is evaluated by MSE, $R^2$, and relative error.

## Results and Evaluation Metrics

All simulation and ML surrogate results are saved in the `results/` directory. This includes:
- Simulation outputs (temperature, stress, plots)
- ML surrogate model and dataset
- **Evaluation metrics** for the surrogate model in `ml_surrogate_eval_metrics.csv` (MSE, $R^2$, relative error)
- Surrogate prediction vs simulation plot (`ml_surrogate_model_eval.png`)

These files enable reproducibility, reporting, and further analysis of model accuracy and performance.

## Material Comparison & Sustainability
The simulator ranks materials by maximum temperature, maximum stress, and safety margin under identical hydrogen flame conditions. This enables informed material selection for sustainable propulsion.

## Future Improvements
- 2D/3D wall modeling
- Coupled fluid–structure interaction
- Full FEA implementation
- Advanced cooling channel modeling

## How to Run
1. Install requirements: `pip install -r requirements.txt`
2. Run main simulation: `python main.py`
3. Generate ML dataset: `python -m ml_surrogate.dataset`
4. Train surrogate: `python -m ml_surrogate.train`
5. Evaluate surrogate: `python -m ml_surrogate.evaluate`

All results are saved in the `results/` directory.
