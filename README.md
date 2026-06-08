## Environment to mimic CoLab on NVIDIA dgx spark

Step 1: Check for Python 3.12

```
python3.12 --version
```

If you don't have it:

```
sudo apt install python3.12 python3.12-venv
```

(or whatever package mechanism NVIDIA provides on the Spark).

Step 2: Create the venv

```
cd ~/venvs
```

or into whatever directory one has made to hold this environment

```
python3.12 -m venv torch-colab

source torch-colab/bin/activate

python -m pip install --upgrade pip setuptools wheel

```
Step 3: Install the Colab PyTorch stack

```
pip install \
    torch==2.11.0+cu128 \
    torchvision==0.26.0+cu128 \
    torchaudio==2.11.0+cu128 \
    --index-url https://download.pytorch.org/whl/cu128
```

Step 4: Install matching ecosystem packages

```
pip install \
    torchdata==0.11.0 \
    accelerate==1.13.0 \
    transformers==5.9.0 \
    triton==3.6.0
```

Step 5: Verify

```
python3 torch_env_info.py
```

