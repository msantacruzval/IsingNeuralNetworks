import netket as nk
import flax.linen as nn
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Define our default neural network architecture
class SimpleFFN(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.Dense(8)(x)
        x = nn.relu(x)
        x = nn.Dense(1)(x)
        return x.squeeze() + 0.0j


def sys_solver(N, h, periodic=True, samples=1008, model='SimpleFFN', lr=0.05, epoch=300, J=-1):
    """
    Solves the ground state of the 1D transverse field Ising model using variational Monte Carlo.

    This function constructs the TFIM Hamiltonian for a spin-1/2 chain of length `N` with transverse field `h` 
    and solves for its ground state using a variational neural network ansatz. It outputs the estimated energy 
    and local magnetizations ⟨σ^x⟩, ⟨σ^y⟩, and ⟨σ^z⟩ at each site. Optionally, it also returns the energy evolution 
    during training.

    Parameters
    ----------
    N : int
        Number of spins in the 1D chain.
    h : float
        Strength of the transverse magnetic field.
    periodic : bool, optional
        Whether to apply periodic boundary conditions (default is True). Forced to False if N = 2.
    samples : int, optional
        Number of Monte Carlo samples used during training (default is 1008).
    model : str, optional
        Choice of variational model. Options:
        - 'SimpleFFN': custom feedforward neural network (default),
        - 'Default'  : NetKet's Jastrow model.
    lr : float, optional
        Learning rate for the Adam optimizer (default is 0.05).
    epoch : int, optional
        Number of optimization steps (default is 300).
    evolution : bool, optional
        If True, return the energy evolution log during training (default is False).
    J : float, optional
        Coupling constant in the Ising Hamiltonian (default is -1 for ferromagnetic interaction).
    show_progress : bool, optional
        Whether to display a training progress bar (default is True).

    Returns
    -------
    If evolution is False:
        energy : float
            Final variational estimate of the ground state energy.
        sigmax : np.ndarray
            Site-resolved expectation values of ⟨σ^x⟩.
        sigmay : np.ndarray
            Site-resolved expectation values of ⟨σ^y⟩.
        sigmaz : np.ndarray
            Site-resolved expectation values of ⟨σ^z⟩.

    If evolution is True:
        energy_log : np.ndarray
            Array of energy values recorded during training.
        energy : float
            Final variational estimate of the ground state energy.
        sigmax : np.ndarray
            Site-resolved expectation values of ⟨σ^x⟩.
        sigmay : np.ndarray
            Site-resolved expectation values of ⟨σ^y⟩.
        sigmaz : np.ndarray
            Site-resolved expectation values of ⟨σ^z⟩.
    """

    if N == 2:
        periodic = False
    
    hi = nk.hilbert.Spin(s=1/2, N=N)

    graph = nk.graph.Chain(length=N, pbc=periodic)

    hamiltonian = nk.operator.Ising(hilbert=hi, graph=graph, h=h, J=J)

    def mag_x(i):
        sigmax = nk.operator.spin.sigmax(hilbert=hi, site=i)
        return sigmax

    def mag_y(i):
        sigmay = nk.operator.spin.sigmay(hilbert=hi, site=i)
        return sigmay

    def mag_z(i):
        sigmaz = nk.operator.spin.sigmaz(hilbert=hi, site=i)
        return sigmaz

    sampler = nk.sampler.MetropolisLocal(hi)

    if model == 'SimpleFFN':
        model = SimpleFFN()
    elif model == 'Default':
        model = nk.models.Jastrow()
    else:
        model == model

    vstate = nk.vqs.MCState(sampler, model, n_samples=samples)

    optimizer = nk.optimizer.Adam(learning_rate=lr)

    gs = nk.driver.VMC(hamiltonian, optimizer, variational_state=vstate)

    log_SimpleFFN = nk.logging.RuntimeLog()

    gs.run(n_iter=epoch, out=log_SimpleFFN, show_progress=False)

    ffn_sigmax = []
    ffn_sigmay = []
    ffn_sigmaz = []
    
    for i in range(N):
        ith_sigmax=vstate.expect(mag_x(i))
        ith_sigmay=vstate.expect(mag_y(i))
        ith_sigmaz=vstate.expect(mag_z(i))
        
        # This mean extracts the data from its dictionary form, it's not an operation
        ffn_sigmax.append(ith_sigmax.mean)
        ffn_sigmay.append(ith_sigmay.mean)
        ffn_sigmaz.append(ith_sigmaz.mean)
        
    return np.array(ffn_sigmax), np.array(ffn_sigmay), np.array(ffn_sigmaz)
    

def magnetizations(model, N_vals, h_vals, lr=0.05, epoch=300, J=-1):
    X_Mag_NSeries = []
    Y_Mag_NSeries = []
    Z_Mag_NSeries = []

    for N in N_vals:
        X_magnetization = []
        Y_magnetization = []
        Z_magnetization = []
        for i in h_vals:
            sigmax, sigmay, sigmaz = sys_solver(N=N, h=i, samples=3008, model=model, lr=lr, epoch=epoch, J=J)
            
            X_magnetization.append(np.mean(sigmax))
            Y_magnetization.append(np.mean(sigmay))
            Z_magnetization.append(np.mean(sigmaz))
            
        X_Mag_NSeries.append(X_magnetization)
        Y_Mag_NSeries.append(Y_magnetization)
        Z_Mag_NSeries.append(Z_magnetization)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), layout='tight') 

    # Magnetization data
    mag_series = [X_Mag_NSeries, Y_Mag_NSeries, Z_Mag_NSeries]
    labels = ['x', 'y', 'z']
    ylabels = ['x-Magnetization', 'y-Magnetization', 'z-Magnetization']
    colors = ["red", "blue", "green", "magenta", "orange", "purple"]

    for j, ax in enumerate(axes):
        for i in range(len(N_vals)):
            ax.plot(h_vals, mag_series[j][i], marker='o', label=f'N = {N_vals[i]}', color=colors[i])
        
        ax.set_title(f'QNN {labels[j]}-Magnetization', fontsize=14)
        ax.set_xlabel(r'Field Strength $h$', fontsize=13)
        ax.set_ylabel(ylabels[j], fontsize=13)
        ax.legend(title='System Size')

    plt.suptitle(f"Magnetization Components vs. Transverse Field ({type(model).__name__})", fontsize=20)
    plt.savefig('Figures/magnetizations_example.png', dpi=300)
    plt.show()


def compute_entropy_from_wavefunction(vstate, subsystem_size):
    '''
    A function that calculates the entanglement entropy of a quantum spin chain 
    from its variational wavefunction by computing the von Neumann entropy 
    of the reduced density matrix of a subsystem.
    '''

    wf = vstate.to_array(normalize=True)           # Convert the variational state to a normalized wavefunction array
    L = vstate.hilbert.size                        # Total system size (number of spins)
    
    dim_A = 2**subsystem_size                      # Dimension of subsystem A’s Hilbert space
    dim_B = 2**(L - subsystem_size)                # Dimension of subsystem B’s Hilbert space (rest of system)
    
    reshaped_wf = wf.reshape((dim_A, dim_B))      # Reshape wavefunction into matrix form to represent subsystems A and B
    
    rho_A = reshaped_wf @ reshaped_wf.conj().T    # Compute reduced density matrix for subsystem A by partial trace over B
    
    eigvals = np.linalg.eigvalsh(rho_A)            # Calculate eigenvalues of the reduced density matrix
    
    eigvals = eigvals[eigvals > 1e-12]             # Filter out small eigenvalues (noise)
    
    entropy = -np.sum(eigvals * np.log(eigvals))   # Compute von Neumann entropy
    
    return entropy                                 # Return the entanglement entropy of subsystem A


def run_vmc_entropy(L, h_vals, model, lr, n_iter=300, seed=123):
    '''
    A routine to run the Variational Monte Carlo method using neural network quantum states
    (RBM), to approximate the ground state of the transverse-field Ising model for different values
    of the transverse field h. The ground state is used to extract and return ntanglement entropy.
    '''

    entropies = []

    for h in h_vals:
        # Define the Hilbert space
        hilbert = nk.hilbert.Spin(s=0.5, N=L)
        
        if L == 2:
            graph = nk.graph.Chain(length=L, pbc=False)
        else:
            graph = nk.graph.Chain(length=L, pbc=True)
        
        # Ising Model Hamiltonian
        hamiltonian = nk.operator.Ising(hilbert=hilbert, graph=graph, h=h)
        
        # Initialize a Restricted Boltzmann Machine (RBM) model for the wavefunction
        # model = nk.models.RBM(alpha=1)
        model = model
        
        # Monte Carlo sampling of spin configurations
        sampler = nk.sampler.MetropolisLocal(hilbert=hilbert)
        
        # Variational quantum state with the sampler and model
        vstate = nk.vqs.MCState(sampler, model, n_samples=1008, seed=seed)
        
        optimizer = nk.optimizer.Sgd(learning_rate=lr)
        
        # Variational Monte Carlo driver
        gs = nk.VMC(hamiltonian=hamiltonian, optimizer=optimizer, variational_state=vstate)
        
        # Run the VMC optimization
        gs.run(n_iter=n_iter, out=None, show_progress=False)
                
        # Compute the entanglement entropy for half the chain as the subsystem
        ent = compute_entropy_from_wavefunction(vstate, subsystem_size=L // 2)
        
        # Append entropy observable to its respective list
        entropies.append(ent)

    return entropies


def entropies(model, N_vals, h_vals, lr=0.05, epoch=300):
    
    entropy_data = {}
    
    for L in N_vals:
        print(f"Running for N = {L}...")
        ent_list = run_vmc_entropy(L, h_vals, model, lr, n_iter=epoch, seed=1)  
        entropy_data[L] = {'entropy': ent_list}

    fig, axes = plt.subplots(1, len(N_vals), figsize=(4 * len(N_vals), 4), sharex=True)

    for idx, N in enumerate(N_vals):
        axes[idx].plot(h_vals, entropy_data[N]['entropy'], marker='o', color='darkorange')
        axes[idx].set_title(f"N = {N}")
        axes[idx].set_xlabel("Transverse field $h$")
        axes[idx].set_ylabel("S")
        axes[idx].grid(True)
    
    plt.suptitle(f"Entanglement Entropy", fontsize=20)
    plt.tight_layout()
    plt.savefig('Figures/Entropies_example.png')
    plt.show()