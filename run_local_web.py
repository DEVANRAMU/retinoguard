"""Start the GPU-only local prediction page from IDLE on Windows."""
import os
import runpy
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SITE_PACKAGES = ROOT / ".venv" / "Lib" / "site-packages"
os.chdir(ROOT)
os.environ["TORCH_HOME"] = str(ROOT / "outputs" / "torch_cache")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SITE_PACKAGES))
if sys.platform == "win32":
    os.add_dll_directory(str(SITE_PACKAGES / "torch" / "lib"))

sys.argv = [str(ROOT / "serve_local.py"), "--port", "8765"]
runpy.run_path(str(ROOT / "serve_local.py"), run_name="__main__")
