"""
This demo code trains a Quantum Convolutional Neural Network (QCNN)
to predict the total energy of a system, based on the bispectrum
descriptors. The core structure is adapted from the PennyLane tutorial
on learning from few data points https://pennylane.ai/qml/demos/tutorial_learning_few_data.

The script performs the following steps:
1. Loads atomic data (positions, energies, forces) from an ASE database.
2. Loads pre-calculated bispectrum descriptors for the atoms.
3. Defines the QCNN model with convolutional, pooling, and dense layers.
4. Splits the data into training and testing sets.
5. Trains the QCNN using the JAX and Optax libraries.
6. Evaluates the model's performance by calculating cost and accuracy.
7. Stores the results, including final weights and training metrics, to files.
8. Optional: Visualizes the results using a parity plot.
"""

import jax
import jax.numpy as jnp
import optax
import pennylane as qml
from pennylane import numpy as pnp
import numpy as np
from collections import Counter
import pandas as pd
import glob
import json
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from ase.db import connect

# Set JAX to use CPU and enable 64-bit floating point precision
jax.config.update('jax_platform_name', 'cpu')
jax.config.update("jax_enable_x64", True)

# --- Constants ---
SEED = 0
EV_TO_HATREE = 27.211
NUM_WIRES = 9

rng = np.random.default_rng(seed=SEED)

# --- Data Handling Class ---
class TrainingSet:
    """Represents a single training set with atomic data."""
    def __init__(self, name):
        self.name = name
        self.data = None
        self.positions = None
        self.forces = None
        self.atomic_numbers = None
        self.symbols_dict = None
        self.symbols_array = None
        self.total_energy = None
        self.total_energy_per_atom = None

    def __repr__(self):
        return f'{self.name}'

    def truncate_x(self, x, n_components, skip_standardization=False):
        """
        Performs standardization and PCA truncation on input data.

        Args:
            x (np.ndarray): Input feature data.
            n_components (int): Number of principal components to keep.
            skip_standardization (bool): If True, skips the standardization step.

        Returns:
            np.ndarray: The truncated feature data.
        """
        # Shaping and flattening
        x = np.array(x).reshape(len(x), -1)

        if not skip_standardization:
            try:
                x_mean = x.mean(axis=0)
                x_std = x.std(axis=0)
                # Avoid division by zero
                x = (x - x_mean) / np.where(x_std == 0, 1, x_std)
            except Exception as e:
                print(f"Standardization failed: {e}. Skipping standardization.")
                pass

        # Truncate using PCA
        _, e_vectors = np.linalg.eigh(np.einsum('ji,jk->ik', x, x))
        return np.einsum('ij,jk->ik', x, e_vectors[:, -n_components:])

# --- Data Loading ---
def load_data_from_db(db_file_pattern='./PbMOF.db'):
    """Loads atomic data from an ASE database."""
    training_sets_all = []
    fnames = glob.glob(db_file_pattern)
    for fname in fnames:
        print(f'Loading data from: {fname}')
        db = connect(fname)
        training_sets = []
        for i, row in enumerate(db.select()):
            if all(prop in dir(row.toatoms()) for prop in ['get_positions', 'get_forces', 'get_total_energy']):
                training_set = TrainingSet(f'{fname.split(".db")[0]}_set_{i}')
                training_set.data = row.toatoms()
                syms = training_set.data.get_chemical_symbols()
                symbols = dict(Counter(syms))
                training_set.positions = training_set.data.get_positions()
                training_set.forces = training_set.data.get_forces()
                training_set.atomic_numbers = training_set.data.numbers
                training_set.symbols_dict = symbols
                training_set.symbols_array = [atom.symbol for atom in training_set.data]
                training_set.total_energy = training_set.data.get_total_energy()
                training_set.total_energy_per_atom = training_set.total_energy / len(training_set.data)
                training_sets.append(training_set)
        print(f'Size of training set: {len(training_sets)}')
        training_sets_all.append(training_sets)
    return training_sets_all

def load_qcnn_data(training_sets, bispectrum_file='./bispectrum_PbMOF.npy'):
    """Loads bispectrum descriptors and corresponding energies."""
    bispectrum = np.load(bispectrum_file)
    energies = np.array([ts.total_energy_per_atom for ts in training_sets[0]])
    descriptors = np.array([bispectrum[idx] for idx in range(len(training_sets[0]))])
    return descriptors, energies

def prepare_data_split(descriptors, energies, num_train, num_test, random_generator):
    """Subsamples data for training and testing."""
    total_data_size = len(descriptors)
    train_indices = random_generator.choice(total_data_size, num_train, replace=False)
    test_indices = random_generator.choice(
        np.setdiff1d(np.arange(total_data_size), train_indices), num_test, replace=False
    )

    x_train, x_test = descriptors[train_indices], descriptors[test_indices]
    y_train, y_test = energies[train_indices], energies[test_indices]
    
    # Validate amplitude embedding length
    x_train = x_train.reshape(x_train.shape[0], -1)
    x_test = x_test.reshape(x_test.shape[0], -1)
    if x_train.shape[1] > 2 ** NUM_WIRES or x_test.shape[1] > 2 ** NUM_WIRES:
        raise ValueError(
            f"Descriptor length {x_train.shape[1]} exceeds 2**NUM_WIRES={2 ** NUM_WIRES}. "
            "Apply PCA/feature reduction or increase NUM_WIRES."
        )

    return (
        jnp.asarray(x_train),
        jnp.asarray(y_train),
        jnp.asarray(x_test),
        jnp.asarray(y_test),
        jnp.asarray(train_indices),
        jnp.asarray(test_indices),
    )
# --- QCNN Circuit Definition ---
def convolutional_layer(weights, wires, skip_first_layer=True):
    """Adds a convolutional layer to a circuit."""
    n_wires = len(wires)
    assert n_wires >= 3, "Circuit is too small for a convolutional layer."
    for p in [0, 1]:
        for indx, w in enumerate(wires):
            if indx % 2 == p and indx < n_wires - 1:
                if indx % 2 == 0 and not skip_first_layer:
                    qml.U3(*weights[:3], wires=[w])
                    qml.U3(*weights[3:6], wires=[wires[indx + 1]])
                qml.IsingXX(weights[6], wires=[w, wires[indx + 1]])
                qml.IsingYY(weights[7], wires=[w, wires[indx + 1]])
                qml.IsingZZ(weights[8], wires=[w, wires[indx + 1]])
                qml.U3(*weights[9:12], wires=[w])
                qml.U3(*weights[12:], wires=[wires[indx + 1]])

def pooling_layer(weights, wires):
    """Adds a pooling layer to a circuit."""
    n_wires = len(wires)
    assert n_wires >= 2, "Circuit is too small for a pooling layer."
    for indx, w in enumerate(wires):
        if indx % 2 == 1 and indx < n_wires:
            m_outcome = qml.measure(w)
            qml.cond(m_outcome, qml.U3)(*weights, wires=wires[indx - 1])

def conv_and_pooling(kernel_weights, wires, skip_first_layer=True):
    """Applies both convolutional and pooling layers."""
    convolutional_layer(kernel_weights[:15], wires, skip_first_layer=skip_first_layer)
    pooling_layer(kernel_weights[15:], wires)

def dense_layer(weights, wires):
    """Applies an arbitrary unitary gate to a specified set of wires."""
    qml.ArbitraryUnitary(weights, wires)

def conv_net_geometry(num_wires: int, layers: int) -> int:
    """Return number of surviving wires after `layers` rounds of pooling.
    Matches `wires = wires[::2]` (ceil-halving).
    """
    w = num_wires
    for _ in range(layers):
        w = max(1, (w + 1) // 2)  # ceil(w/2)
    return w

device = qml.device("default.qubit", wires=NUM_WIRES)
@qml.qnode(device, interface="jax")
def conv_net_energy(weights, last_layer_weights, features):
    """
    Defines the QCNN circuit for energy prediction.

    Args:
        weights (np.array): Parameters for the convolution and pool layers.
        last_layer_weights (np.array): Parameters for the final dense layer.
        features (np.array): Input data embedded using AmplitudeEmbedding.

    Returns:
        float: The expected energy value in Hartrees.
    """
    layers = weights.shape[1]
    wires = list(range(NUM_WIRES))
    # Ensure descriptor length fits amplitude embedding (<= 2**NUM_WIRES)
    if features.shape[0] > 2 ** NUM_WIRES:
        raise ValueError(
            f"Descriptor length {features.shape[0]} exceeds 2**NUM_WIRES={2 ** NUM_WIRES}. "
            "Reduce features (e.g., PCA) or increase NUM_WIRES."
        )
    # Ensure descriptor length fits amplitude embedding (<= 2**NUM_WIRES)
    if features.shape[0] > 2 ** NUM_WIRES:
        raise ValueError(
            f"Descriptor length {features.shape[0]} exceeds 2**NUM_WIRES={2 ** NUM_WIRES}. "
            "Reduce features (e.g., PCA) or increase NUM_WIRES."
        )

    qml.AmplitudeEmbedding(features=features, wires=wires, pad_with=0., normalize=True)
    qml.Barrier(wires=wires, only_visual=True)

    for j in range(layers):
        conv_and_pooling(weights[:, j], wires, skip_first_layer=(j != 0))
        wires = wires[::2]
        qml.Barrier(wires=wires, only_visual=True)

    expected_size = 4 ** len(wires) - 1
    assert last_layer_weights.size == expected_size, (
        f"The size of the last layer weights vector is incorrect! "
        f"Expected {expected_size}, Given {last_layer_weights.size}"
    )
    dense_layer(last_layer_weights, wires)
    return qml.expval(EV_TO_HATREE * qml.PauliZ(0))

# --- Training and Evaluation ---
def init_weights(layers: int = 2):
    """Initializes random weights for the QCNN model."""
    weights = pnp.random.normal(loc=0, scale=1, size=(18, layers), requires_grad=True)
    surviving = conv_net_geometry(NUM_WIRES, layers)
    weights_last = pnp.random.normal(loc=0, scale=1, size=(4 ** surviving - 1,), requires_grad=True)
    return jnp.array(weights), jnp.array(weights_last)

@jax.jit
def compute_energy_out(weights, weights_last, features):
    """Computes the energy output from the QCNN for multiple features."""
    energy_fn = lambda w, wl, f: conv_net_energy(w, wl, f)
    return jax.vmap(energy_fn, in_axes=(None, None, 0))(weights, weights_last, features)

@jax.jit
def compute_energy_cost(weights, weights_last, features, energies):
    """Computes the mean squared error loss."""
    predicted_energies = compute_energy_out(weights, weights_last, features)
    loss = jnp.average((predicted_energies - energies) ** 2)
    return loss

@jax.jit
def compute_energy_accuracy(weights, weights_last, features, energies):
    """Computes the accuracy metric (1 - RMSE/norm(energies))."""
    predicted_energies = compute_energy_out(weights, weights_last, features)
    rmse = jnp.sqrt(jnp.average((predicted_energies - energies) ** 2))
    return 1.0 - rmse / jnp.linalg.norm(energies)

energy_value_and_grad = jax.jit(jax.value_and_grad(compute_energy_cost, argnums=[0, 1]))

def train_qcnn(n_train, n_test, n_epochs, descriptors, energies, random_generator):
    """
    Trains the QCNN model for a specified number of epochs.

    Args:
        n_train (int): Number of training examples.
        n_test (int): Number of test examples.
        n_epochs (int): Number of training epochs.
        descriptors (np.ndarray): The full set of bispectrum descriptors.
        energies (np.ndarray): The full set of energies.
        random_generator (np.random.Generator): Random number generator.

    Returns:
        dict: A dictionary containing training and testing metrics.
    """
    # Load and split data
    x_train, y_train, x_test, y_test, train_id, test_id = prepare_data_split(
        descriptors, energies, n_train, n_test, random_generator
    )

    # Initialize weights and optimizer
    weights, weights_last = init_weights()
    cosine_decay_scheduler = optax.cosine_decay_schedule(0.1, decay_steps=n_epochs, alpha=0.95)
    optimizer = optax.adam(learning_rate=cosine_decay_scheduler)
    opt_state = optimizer.init((weights, weights_last))

    # Data containers
    train_metrics = {'cost': [], 'acc': [], 'out': [], 'E': []}
    test_metrics = {'cost': [], 'acc': [], 'out': [], 'E': []}

    for step in range(n_epochs):
        # Training step
        train_cost, grads = energy_value_and_grad(weights, weights_last, x_train, y_train)
        updates, opt_state = optimizer.update(grads, opt_state)
        weights, weights_last = optax.apply_updates((weights, weights_last), updates)
        
        # Compute and store metrics
        train_out = compute_energy_out(weights, weights_last, x_train)
        train_metrics['cost'].append(train_cost)
        train_metrics['acc'].append(compute_energy_accuracy(weights, weights_last, x_train, y_train))
        train_metrics['out'].append(train_out)
        train_metrics['E'].append(y_train)

        test_out = compute_energy_out(weights, weights_last, x_test)
        test_cost = compute_energy_cost(weights, weights_last, x_test, y_test)
        test_acc = compute_energy_accuracy(weights, weights_last, x_test, y_test)
        test_metrics['cost'].append(test_cost)
        test_metrics['acc'].append(test_acc)
        test_metrics['out'].append(test_out)
        test_metrics['E'].append(y_test)

    # Return results
    results = {
        'n_train': [n_train] * n_epochs,
        'step': np.arange(1, n_epochs + 1, dtype=int),
        'train_cost': train_metrics['cost'],
        'train_acc': train_metrics['acc'],
        'test_cost': test_metrics['cost'],
        'test_acc': test_metrics['acc'],
        'E_train': train_metrics['E'],
        'E_test': test_metrics['E'],
        'train_out': train_metrics['out'],
        'test_out': test_metrics['out']
    }
    
    return results, (weights, weights_last, train_id, test_id)

def run_experiment(train_sizes, n_test, n_epochs, n_reps, descriptors, energies, random_generator):
    """
    Runs the QCNN training for multiple training set sizes and repetitions.

    Args:
        train_sizes (list[int]): A list of training set sizes to test.
        n_test (int): Number of test examples.
        n_epochs (int): Number of training epochs.
        n_reps (int): Number of repetitions for each training size.
        descriptors (np.ndarray): The full set of bispectrum descriptors.
        energies (np.ndarray): The full set of energies.
        random_generator (np.random.Generator): Random number generator.

    Returns:
        tuple: A tuple containing the results DataFrame and lists of final weights and indices.
    """
    results_df = pd.DataFrame()
    final_weights, final_weights_last, train_indices, test_indices = [], [], [], []

    for n_train in train_sizes:
        print(f'Starting training for size: {n_train}')
        size_results_df = pd.DataFrame()
        
        for rep in range(n_reps):
            print(f'--- Repetition {rep+1}/{n_reps} ---')
            results, (weights, weights_last, train_id, test_id) = train_qcnn(
                n_train, n_test, n_epochs, descriptors, energies, random_generator
            )
            size_results_df = pd.concat([size_results_df, pd.DataFrame.from_dict(results)], axis=0, ignore_index=True)
            final_weights.append(weights)
            final_weights_last.append(weights_last)
            train_indices.append(train_id.tolist())
            test_indices.append(test_id.tolist())
            
        results_df = pd.concat([results_df, size_results_df])
        print(f'Training for size {n_train}: done')

    return results_df, final_weights, final_weights_last, train_indices, test_indices

def analyze_and_visualize_results(results_df):
    """
    Analyzes and visualizes the results of the training experiment.
    """
    # Analysis for 800 training sets
    z1 = [results_df["train_out"].iloc[i] - results_df["E_train"].iloc[i] for i in range(50999, 60000, 1000)]
    z2 = [results_df["test_out"].iloc[i] - results_df["E_test"].iloc[i] for i in range(50999, 60000, 1000)]
    
    train_rmse_800 = np.sqrt(np.mean((np.array(z1))**2, axis=1))
    test_rmse_800 = np.sqrt(np.mean((np.array(z2))**2, axis=1))
    gen_err_800 = train_rmse_800 - test_rmse_800
    
    print('--- Results for 800 training sets ---')
    print(f'Training RMSE mean: {np.mean(train_rmse_800):.6f}')
    print(f'Testing RMSE mean: {np.mean(test_rmse_800):.6f}')
    print(f'Generalization error mean: {np.mean(gen_err_800):.6f}')
    print(f'Training RMSE std: {np.std(train_rmse_800):.6f}')
    print(f'Testing RMSE std: {np.std(test_rmse_800):.6f}')
    print(f'Generalization error std: {np.std(gen_err_800):.6f}')
    
    # Analysis for 400 training sets
    z3 = [results_df["train_out"].iloc[i] - results_df["E_train"].iloc[i] for i in range(40999, 50000, 1000)]
    z4 = [results_df["test_out"].iloc[i] - results_df["E_test"].iloc[i] for i in range(40999, 50000, 1000)]

    train_rmse_400 = np.sqrt(np.mean((np.array(z3))**2, axis=1))
    test_rmse_400 = np.sqrt(np.mean((np.array(z4))**2, axis=1))
    gen_err_400 = train_rmse_400 - test_rmse_400
    
    print('\n--- Results for 400 training sets ---')
    print(f'Training RMSE mean: {np.mean(train_rmse_400):.6f}')
    print(f'Testing RMSE mean: {np.mean(test_rmse_400):.6f}')
    print(f'Generalization error mean: {np.mean(gen_err_400):.6f}')
    print(f'Training RMSE std: {np.std(train_rmse_400):.6f}')
    print(f'Testing RMSE std: {np.std(test_rmse_400):.6f}')
    print(f'Generalization error std: {np.std(gen_err_400):.6f}')
    
    # Visualize the parity plot
    parity_index = 46999
    x_train_plot = results_df["train_out"].iloc[parity_index]
    y_train_plot = results_df["E_train"].iloc[parity_index]
    x_test_plot = results_df["test_out"].iloc[parity_index]
    y_test_plot = results_df["E_test"].iloc[parity_index]
    
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.scatter(y_train_plot, x_train_plot, label='Training Sets')
    ax.scatter(y_test_plot, x_test_plot, color='red', label='Testing Sets')
    
    # Plot y=x line
    min_val = min(min(y_train_plot), min(y_test_plot))
    max_val = max(max(y_train_plot), max(y_test_plot))
    ax.plot([min_val, max_val], [min_val, max_val], color='black', linestyle='--', label='Perfect Prediction')

    ax.legend(fontsize=12, loc="upper left")
    ax.set_xlabel(r'$\bf{E_{DFT}\ (eV/atom)}$', fontweight='bold', fontsize=14)
    ax.set_ylabel(r'$\bf{E_{QMLM}\ (eV/atom)}$', fontweight='bold', fontsize=14)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.tick_params(axis='both', which='major', labelsize=12)
    plt.title('Parity Plot of Predicted vs. True Energies', fontsize=16, fontweight='bold')
    plt.show()

# --- Main Execution Block ---
if __name__ == "__main__":
    # Load data
    all_training_sets = load_data_from_db()
    descriptors_all, energies_all = load_qcnn_data(all_training_sets)

    # Optional PCA Truncation
    # n_components = 256
    # descriptors_all = TrainingSet('PbMOF_BTC_MD').truncate_x(descriptors_all, n_components, skip_standardization=True)

    # Experiment parameters
    N_TEST = 100
    N_EPOCHS = 1000
    N_REPS = 10
    TRAIN_SIZES = [20, 50, 100, 200, 400, 800]

    # Run the experiment
    results_df, final_weights, final_weights_last, train_indices, test_indices = run_experiment(
        TRAIN_SIZES, N_TEST, N_EPOCHS, N_REPS, descriptors_all, energies_all, rng
    )

    # Save results
    results_df.to_pickle("./qcnn_results_df.pkl")
    np.save("./qcnn_final_weights.npy", np.array(final_weights))
    np.save("./qcnn_final_weights_last.npy", np.array(final_weights_last))
    np.save("./qcnn_test_indices.npy", np.array(test_indices))
    
    with open("./train_indices.json", 'w') as fp:
        json.dump(train_indices, fp)
        
    print('Training for all sizes: done')

    # Analyze and visualize (Optional)
    #analyze_and_visualize_results(results_df)
