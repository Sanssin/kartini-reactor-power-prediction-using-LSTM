import numpy as np
from pathlib import Path

def check_numpy_splits(splits_dir="data/splits"):
    # Mencari path relatif terhadap lokasi file script ini
    base_dir = Path(__file__).parent.parent
    splits_path = base_dir / splits_dir
    
    files = ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]
    
    print("="*60)
    print(" INSPEKSI DATA SPLITS UNTUK LSTM ")
    print("="*60)
    
    if not splits_path.exists():
        print(f"❌ [ERROR] Direktori tidak ditemukan: {splits_path}")
        return

    for f in files:
        file_path = splits_path / f"{f}.npy"
        if not file_path.exists():
            print(f"❌ [GAGAL] File tidak ditemukan: {f}.npy")
            continue
            
        arr = np.load(file_path)
        
        # 1. Cek Shape & Dtype
        shape = arr.shape
        dtype = arr.dtype
        
        # 2. Cek NaN / Inf
        has_nan = np.isnan(arr).any()
        has_inf = np.isinf(arr).any()
        
        # 3. Cek Range (Scaling)
        min_val = np.min(arr)
        max_val = np.max(arr)
        
        # Evaluasi Kelayakan
        is_good = True
        issues = []
        
        if has_nan or has_inf:
            is_good = False
            issues.append("Mengandung NaN/Inf")
            
        if "X" in f and len(shape) != 3:
            is_good = False
            issues.append(f"Dimensi X harus 3D, didapat {len(shape)}D")
            
        if "y" in f and len(shape) != 1:
            is_good = False
            issues.append(f"Dimensi y harus 1D, didapat {len(shape)}D")
             
        status_icon = "✅" if is_good else "❌"
        
        print(f"{status_icon} {f:<8} | Shape: {str(shape):<15} | dtype: {dtype}")
        print(f"             | Range: [{min_val:.4f}, {max_val:.4f}] | NaN/Inf: {has_nan}/{has_inf}")
        if issues:
            print(f"             | ⚠️ Masalah: {', '.join(issues)}")
        print("-" * 60)

if __name__ == "__main__":
    check_numpy_splits()
