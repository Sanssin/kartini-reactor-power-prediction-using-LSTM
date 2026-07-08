import os
import sys
import webbrowser
from threading import Timer

# ==============================================================================
# PENGATURAN HARDWARE AMAN (NO CUDA/GPU)
# ==============================================================================
# Memaksa TensorFlow untuk hanya menggunakan CPU.
# Ini mencegah aplikasi crash di komputer yang tidak memiliki GPU NVIDIA 
# atau tidak menginstal driver CUDA dengan benar.
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
# Matikan pesan warning/info TensorFlow di terminal agar bersih
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import streamlit.web.cli as stcli

def open_browser():
    """Membuka browser otomatis ke alamat lokal Streamlit."""
    print("Membuka browser UI...")
    webbrowser.open_new("http://localhost:8501")

if __name__ == '__main__':
    print("=== MEMULAI SIMULATOR REAKTOR KARTINI ===")
    print("Mempersiapkan model AI... (Menggunakan mode CPU yang aman)")
    
    # Deteksi apakah kode sedang berjalan sebagai file Executable (.exe)
    if getattr(sys, 'frozen', False):
        # Jika .exe, PyInstaller mengekstrak file ke folder temporary (MEIPASS)
        application_path = sys._MEIPASS
        # Pindah direktori kerja ke temporary agar app.py bisa menemukan folder models/ dan data/
        os.chdir(application_path)
    
    # Pasang timer untuk membuka browser 2 detik dari sekarang
    # (Memberi waktu server Streamlit untuk menyala terlebih dahulu)
    Timer(2, open_browser).start()
    
    # Perintah internal untuk menjalankan Streamlit
    sys.argv = [
        "streamlit", 
        "run", 
        "app.py", 
        "--server.port", "8501", 
        "--server.headless", "true",
        "--global.developmentMode", "false"
    ]
    
    # Mulai server!
    sys.exit(stcli.main())
