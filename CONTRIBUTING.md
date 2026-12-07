# Member Contributions

## Matías
I worked to establish a working foundation for the theoretical basis of the project, and wrote the basis code for finding the wavefunction from which the final $\langle \sigma^x \rangle$ observable could be measured. My contributions include writing a markdown file to aid other member's understanding of the physical and ML approaches (including the Variational Monte Carlo sampling, and a neural network wavefunction inspired from Jan's approach) that would be part of the project going forward. Moreover, I streamlined and merged the code from other members into a cohesive repository and the `Results.ipynb` notebook. I also helpef refine the final workflow with the theory, and wrote the `neural_TFIM.py` script and the `Workflow_Example.ipynb` notebook using mine and Jessey's code to easily reproduce all of our results with a custom network architecture. I also worked on the documentation of the repository (the `README.md` file) and improved its readability.


## Jan
In this project, on top of studying the Transverse Ising Model, I implemented a custom neural network wavefunction using JAX and Flax (nnx) to study the ground state of the 1D Transverse Field Ising Model. Instead of using NetKet’s built-in models, I designed my own feed-forward network to approximate the quantum state. I measured the average values of $\langle \sigma^z \rangle$ and $\langle \sigma^x \rangle$ across varying transverse fields to identify the quantum phase transition. By analyzing these results, I estimated the critical point where the system transitions from ordered to disordered. This code, with the help of Matias, was then in turn transformed to form the basis of the final project.


## Jean
In this project, I investigated an observable called Two-Body correlation. Building on my fellow teammates hard work, I recycled relevant optimization codes and used handy netket operators to construct two functions which initializes a new states and a function which efficiently (and vectorized as much as possible) generates the correlation matrices based on the correlation equation (see markdown). This observable is handy when trying to localize a phase transition and see how a site's spin is correlated to neighbouring sites. The initial plan was to only investigate the correlation in $\sigma^z$  but here I tried to implement it for $\sigma^x$ aswell. 

As Matías' results indicated, a model comparison is relevant for magnetizations so one has also been conducted here. This is done to see if our simplified model could handle correlations. I also fixed some other plots to make them more efficient and esthetic (slay).

## Jessey
I investigated how the entanglement entropy can provide deeper insights into the quantum phase transition in the transverse-field Ising model. Motivated by the idea that entropy captures quantum correlations beyond traditional observables like magnetization, I implemented a function to compute the von Neumann entanglement entropy for a subsystem of the spin chain. 

Using a Variational Monte Carlo (VMC) approach with a Restricted Boltzmann Machine (RBM) as the wavefunction ansatz, I optimized the ground state of the system. I then computed and plotted the entanglement entropy across different system sizes and transverse field values. 

The results clearly show a notable drop in entropy beyond the critical field value $h = 1$, aligning with theoretical expectations of a quantum phase transition.