# PINN for Lighthill’s Acoustic Analogy (Monopole Source)

This project implements a Physics-Informed Neural Network (PINN) to solve the Lighthill Analogy, focusing on the sound radiation from a monopole source. 

P) The Physics: Lighthill's Equation
Lighthill’s analogy rearranges the Navier-Stokes equations into a wave equation form. For a monopole source in a stationary medium

I) Implementation Details
The network is trained to approximate the acoustic pressure/density field by minimizing the residual of the wave equation.

L) Loss Components:
1. **PDE Residual:** Ensures the output satisfies the Lighthill wave equation.
2. **Boundary Conditions (BC):** Enforces radiation conditions to prevent artificial reflections.
3. **Initial Conditions (IC):** Defines the state of the field at $t=0$.

P) Project Structure
* `test_torch.py`: Main script containing the model architecture and training loop.
* `gpu.py`: Handles CUDA/CPU device allocation.
* `pinn_monopole_final.pt`: The trained model state.

R) Results
The model successfully captures the spherical wave propagation from the monopole source. (Tip: Insert your `pinn_vs_analytic_slice.png` here to show accuracy).
