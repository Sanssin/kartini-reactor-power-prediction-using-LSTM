import pandas as pd
import os
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name in ["scripts", "src", "notebooks"] else Path(__file__).resolve().parent

def extract_latest_rod_worth(input_excel_path, output_csv_path):
    print(f"Membaca data dari: {input_excel_path}...")
    
    # Load dataset
    df = pd.read_excel(input_excel_path)
    
    # Mencari tanggal eksperimen kalibrasi terbaru
    latest_date = df['tanggal'].max()
    print(f"Data eksperimen terbaru ditemukan pada tanggal: {latest_date.date()}")
    
    # Filter data hanya untuk eksperimen terbaru
    df_latest = df[df['tanggal'] == latest_date].copy()
    
    # Mapping ID batang ke Nama dan Kolom Posisi
    rod_config = {
        1: {'nama': 'Regulating', 'pos_col': 'posisi_regulating'},
        2: {'nama': 'Shim', 'pos_col': 'posisi_shim'},
        3: {'nama': 'Safety', 'pos_col': 'posisi_safety'}
    }
    
    extracted_data = []
    
    for rod_id, config in rod_config.items():
        subset = df_latest[df_latest['batang_kalibrasi'] == rod_id].copy()
        
        # Urutkan berdasarkan posisi
        subset = subset.sort_values(by=config['pos_col'])
        
        # Ambil kolom yang diperlukan saja
        for _, row in subset.iterrows():
            extracted_data.append({
                'batang_id': rod_id,
                'nama_batang': config['nama'],
                'posisi_pct': row[config['pos_col']],
                'sigma_rho': row['sigma_rho']
            })
            
    # Buat DataFrame baru untuk CSV
    df_csv = pd.DataFrame(extracted_data)
    
    # Buat direktori output jika belum ada
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    
    # Simpan ke CSV
    df_csv.to_csv(output_csv_path, index=False)
    
    print(f"Berhasil mengekstrak {len(df_csv)} baris data ke: {output_csv_path}")
    print("\n--- Sampel Data ---")
    print(df_csv.head(3))
    print("...")
    print(df_csv.tail(3))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ekstrak data kalibrasi terbaru ke CSV")
    parser.add_argument(
        "--input", 
        default=str(PROJECT_ROOT / "data" / "raw" / "3batangkendali20212026fix5.xlsx"), 
        help="Path file excel raw data"
    )
    parser.add_argument(
        "--output", 
        default=str(PROJECT_ROOT / "data" / "processed" / "latest_rod_worth.csv"), 
        help="Path output file CSV"
    )
    
    args = parser.parse_args()
    
    extract_latest_rod_worth(args.input, args.output)
