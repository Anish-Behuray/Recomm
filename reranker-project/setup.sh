#!/usr/bin/env bash
# One-time local environment setup. Run from repo root: bash setup.sh
set -e

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name reranker-project \
       --display-name "Python (reranker-project)"

echo ""
echo "Setup complete."
echo "Activate: source .venv/bin/activate"
echo "Launch:   jupyter notebook notebooks/"
echo ""
python3 -c "
import torch
print('GPU available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device:', torch.cuda.get_device_name(0))
"
