import numpy as np
import pennylane as qml
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# Load one sample
X_train = np.load('X_train_pca.npy')
x_sample = X_train[0]

n_qubits = 4

# ============ ANGLE ENCODING CIRCUIT ============
dev = qml.device("lightning.qubit", wires=n_qubits)

@qml.qnode(dev)
def angle_circuit(x):
    qml.AngleEmbedding(x, wires=range(n_qubits))
    qml.adjoint(qml.AngleEmbedding)(x, wires=range(n_qubits))
    return qml.state()

fig_angle, ax_angle = qml.draw_mpl(angle_circuit, 
                                    style="black_white")(x_sample)
ax_angle.set_title("Angle Encoding Kernel Circuit", 
                    fontsize=14, fontweight='bold', pad=15)
fig_angle.savefig('circuit_angle.png', dpi=300, 
                   bbox_inches='tight', facecolor='white')
plt.close()
print("Angle circuit saved!")

# ============ AMPLITUDE ENCODING CIRCUIT ============
@qml.qnode(dev)
def amplitude_circuit(x):
    qml.AmplitudeEmbedding(x, wires=range(n_qubits), 
                           normalize=True, pad_with=0)
    qml.adjoint(qml.AmplitudeEmbedding)(x, wires=range(n_qubits), 
                                        normalize=True, pad_with=0)
    return qml.state()

fig_amp, ax_amp = qml.draw_mpl(amplitude_circuit, 
                                style="black_white")(x_sample)
ax_amp.set_title("Amplitude Encoding Kernel Circuit", 
                  fontsize=14, fontweight='bold', pad=15)
fig_amp.savefig('circuit_amplitude.png', dpi=300, 
                 bbox_inches='tight', facecolor='white')
plt.close()
print("Amplitude circuit saved!")

# ============ IQP ENCODING CIRCUIT ============
@qml.qnode(dev)
def iqp_circuit(x):
    qml.IQPEmbedding(x, wires=range(n_qubits))
    qml.adjoint(qml.IQPEmbedding)(x, wires=range(n_qubits))
    return qml.state()

fig_iqp, ax_iqp = qml.draw_mpl(iqp_circuit, 
                                 style="black_white")(x_sample)
ax_iqp.set_title("IQP Encoding Kernel Circuit", 
                  fontsize=14, fontweight='bold', pad=15)
fig_iqp.savefig('circuit_iqp.png', dpi=300, 
                 bbox_inches='tight', facecolor='white')
plt.close()
print("IQP circuit saved!")

# ============ ALL THREE TOGETHER ============
fig, axes = plt.subplots(3, 1, figsize=(14, 18))
fig.patch.set_facecolor('white')

circuits = [
    (angle_circuit, "Angle Encoding Kernel Circuit"),
    (amplitude_circuit, "Amplitude Encoding Kernel Circuit"),
    (iqp_circuit, "IQP Encoding Kernel Circuit")
]

for i, (circuit, title) in enumerate(circuits):
    sub_fig, sub_ax = qml.draw_mpl(circuit, 
                                    style="black_white")(x_sample)
    sub_fig.savefig(f'temp_circuit_{i}.png', dpi=300, 
                     bbox_inches='tight', facecolor='white')
    plt.close(sub_fig)

import matplotlib.image as mpimg

fig, axes = plt.subplots(3, 1, figsize=(14, 18))
fig.patch.set_facecolor('white')
titles = ["(a) Angle Encoding Kernel Circuit",
          "(b) Amplitude Encoding Kernel Circuit", 
          "(c) IQP Encoding Kernel Circuit"]

for i, (ax, title) in enumerate(zip(axes, titles)):
    img = mpimg.imread(f'temp_circuit_{i}.png')
    ax.imshow(img)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    ax.axis('off')

plt.suptitle('Quantum Kernel Circuits for All Three Encoding Methods', 
             fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('circuit_all_three.png', dpi=300, 
             bbox_inches='tight', facecolor='white')
plt.show()
print("Combined circuit diagram saved!")