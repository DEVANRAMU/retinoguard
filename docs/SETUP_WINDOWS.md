# Windows + NVIDIA setup

1. Install Git, Python 3.10 and a current NVIDIA driver.
2. Open PowerShell in the cloned repository.
3. Create and activate a virtual environment:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

4. Install CUDA-enabled PyTorch and torchvision wheels matching the installed NVIDIA driver from https://pytorch.org/get-started/locally/. Do not install CPU-only wheels for GPU training.
5. Install the remaining packages:

```powershell
pip install -r requirements.txt
python -m retinaguard.cli check-env
```

6. Start with `num_workers: 0` on Windows. Reduce `batch_size` if GPU memory is exhausted.

Keep Kaggle credentials outside the repository. Do not commit datasets, patient identifiers, model checkpoints or training logs. CUDA availability must be checked on the target Windows machine; it is not established by source-code tests.
