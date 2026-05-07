# Import library
import numpy as np
import matplotlib.pyplot as plt

# Buat kelas Perceptron
class Perceptron:
    # Simpan learning rate dan max epoch dalam konstruktor
    def __init__(self, alpha=0.1, epoch=10):
        self.alpha = alpha
        self.epoch = epoch

    # Fungsi menghitung nilai y_in atau net
    def weighted_sum(self, X):
        return np.dot(X, self.w_[1:]) + self.w_[0]

    # Fungsi menerapkan fungsi aktivasi bipolar
    def predict(self, X):
        return np.where(self.weighted_sum(X) >= 0.0, 1, -1)

    # Fungsi membuat simulasi garis pemisah data
    def plot_decision_boundary(self, X, t, epoch):
        plt.figure(figsize=(6, 6))

        # Membuat titik data input (scatter dengan warna berdasarkan target)
        colors = t.ravel()
        plt.scatter(X[:, 0], X[:, 1], c=colors, marker='o', edgecolors='k', cmap=plt.cm.RdYlBu, s=80, zorder=5)

        # Menentukan limit tampilan bidang grafik
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

        # Membuat garis pemisah
        # w[0]*1 + w[1]*x1 + w[2]*x2 = 0  =>  x2 = -(w[0] + w[1]*x1) / w[2]
        x_vals = np.linspace(x_min, x_max, 100)

        if self.w_[2] != 0:
            y_vals = -(self.w_[0] + self.w_[1] * x_vals) / self.w_[2]
            plt.plot(x_vals, y_vals, 'b-', label=f'Decision boundary (Epoch {epoch + 1})')
        else:
            plt.axvline(x=0, color='b', label=f'Decision boundary (Epoch {epoch + 1})')

        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)
        plt.title(f"Decision Boundary Pada Epoch {epoch + 1}")
        plt.xlabel('X1')
        plt.ylabel('X2')
        plt.legend()
        plt.tight_layout()
        plt.show()

    # Fungsi utama Perceptron
    def fit(self, X, t):
        # Inisialisasi bobot dan bias awal = 0
        self.w_ = np.zeros(1 + X.shape[1])

        # Menyimpan hasil pada HasilPerceptron.txt
        with open("HasilPerceptron.txt", "w") as f:
            f.write("Masalah OR dengan Perceptron\n")
            f.write("----------------------------\n")
            f.write(f"Input :\n{X}\n")
            f.write(f"Target:\n{t}\n")
            f.write(f"Bobot awal : {self.w_[1:]}\n")
            f.write(f"Bias awal  : {self.w_[0]}\n")
            f.write(f"Learning rate : {self.alpha}\n")
            f.write(f"Max Epoch     : {self.epoch}\n")

            # Iterasi Perceptron (Epoch)
            for epoch in range(self.epoch):
                f.write(f"\nEpoch {epoch + 1}/{self.epoch}\n")
                f.write("----------\n")
                error = np.array([])

                # Iterasi setiap pasang matriks input dengan targetnya
                for xi, target in zip(X, t):
                    # Periksa input dengan model Perceptron
                    y_pred = self.predict(xi)

                    # Periksa apakah output sesuai target, jika iya maka error = 0
                    error = np.append(error, target - y_pred)

                    # Modifikasi bobot dengan Delta Rule, jika error = 0 maka bobot tetap
                    update = self.alpha * error[-1]

                    # Modifikasi bobot w
                    self.w_[1:] += update * xi

                    # Modifikasi bias b
                    self.w_[0] += update

                    # Menuliskan hasil tiap iterasi input pada satu epoch
                    f.write(f"Input: {xi}, Target: {target}, Predict: {y_pred}, "
                            f"Error: {error[-1]}, Bobot: {self.w_[1:]}, Bias: {self.w_[0]}\n")

                # Simulasikan garis pemisah model Perceptron setelah setiap epoch
                self.plot_decision_boundary(X, t, epoch)

                # Menuliskan penjumlahan kuadrat error setiap input
                sse = sum(error ** 2)
                f.write(f"Sum Square Error(SSE): {sse}\n")

                # Periksa kondisi berhenti
                if sse == 0 or epoch + 1 == self.epoch:
                    f.write("-----------------------------------------------------------\n")
                    f.write(f"Pelatihan berhenti pada epoch ke-{epoch + 1} karena ")
                    f.write("Sum Square Error(SSE) mencapai target.\n" if epoch + 1 != self.epoch else "max epoch tercapai.\n")
                    f.write(f"\nBobot akhir : {self.w_[1:]}\n")
                    f.write(f"Bias akhir  : {self.w_[0]}")
                    break