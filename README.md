# H1D024016-PraktikumKB-Pertemuan6

Repositori ini berisi implementasi studi kasus **Perceptron** dan **Backpropagation** sesuai materi praktikum ke-6 mata kuliah Kecerdasan Buatan.

## 📘 Deskripsi
- **Perceptron (OR Problem)**  
  Model jaringan syaraf tiruan sederhana dengan satu layer, digunakan untuk menyelesaikan masalah logika OR. Visualisasi berupa *decision boundary* yang berubah tiap epoch.
- **Backpropagation (XOR Problem)**  
  Model jaringan multi-layer dengan hidden layer, digunakan untuk menyelesaikan masalah XOR yang tidak bisa dipisahkan secara linier. Visualisasi berupa grafik penurunan error (*Sum Square Error*) tiap epoch.

## 📂 Struktur File
- `Perceptron.py` → Kelas Perceptron, fungsi aktivasi bipolar, training dengan Delta Rule, serta visualisasi decision boundary.
- `Perceptron_or.py` → Script eksekusi untuk kasus OR, memanggil model Perceptron.
- `Backpropagation.py` → Kelas Backpropagation, fungsi aktivasi tanh, proses forward & backward propagation, serta visualisasi error.
- `Backpropagation_xor.py` → Script eksekusi untuk kasus XOR, memanggil model Backpropagation.

## ⚙️ Cara Menjalankan
1. Clone repositori ini:
   ```bash
   git clone https://github.com/<username>/<NIM>-PraktikumKB-Pertemuan6.git
   cd <NIM>-PraktikumKB-Pertemuan6

2. Jalankan kasus OR:
   ```bash
   python Perceptron_or.py
Output: visualisasi decision boundary tiap epoch dan file HasilPerceptron.txt.

3. Jalankan kasus XOR:
   ```bash
   python Backpropagation_xor.py

Output: grafik penurunan error dan file hasilBackpropagation.txt.
