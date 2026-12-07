"""
SCRIPT 00 - check the installation (roadmap Step 1). Run first:  python scripts/00_check_setup.py
It checks that all libraries import, tells you if a GPU is used, reads the config and times a small PyTorch operation.
"""
import sys, os, pathlib, time, importlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

def check_imports():
    """check_imports(): tries to import each required library and prints its version, or MISSING with the install hint.
    Returns True if all required libraries are present."""
    required = ["numpy", "scipy", "pandas", "matplotlib", "sklearn", "yaml", "h5py", "joblib", "tqdm", "torch"]
    optional = ["sbi"]
    all_ok = True
    for name in required + optional:
        try:
            mod = importlib.import_module(name)
            print(f"  OK       {name:12s} {getattr(mod, '__version__', '')}")
        except Exception as e:
            tag = "MISSING " if name in required else "optional"
            print(f"  {tag} {name:12s} -> install it (see README.md). ({type(e).__name__})")
            if name in required:
                all_ok = False
    return all_ok

if __name__ == "__main__":
    print("Python:", sys.version.split()[0])
    print("Libraries:")
    ok = check_imports()
    if ok:
        import torch
        from src.config import load_config, get_device
        cfg = load_config()
        dev = get_device()
        print(f"Device used by the code: {dev}  (cpu is fine for the prototype)")
        print("CPU threads for PyTorch:", torch.get_num_threads())
        a = torch.randn(50, 68, device=dev); b = torch.randn(68, 68, device=dev)
        t0 = time.time()
        for _ in range(20000):
            c = torch.sigmoid(a @ b)
        print(f"20000 small matrix steps took {time.time() - t0:.1f} s (a rough speed test for the simulator)")
        print("Config loaded. Prototype dataset size:", cfg["dataset"]["n_sims"])
        print("\nSETUP OK")
    else:
        print("\nSome required libraries are missing. Fix them and run this script again.")
