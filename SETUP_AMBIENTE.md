# Setup Local (venv + pip)
python3 -m venv .venv # py -3.12 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
#pip install --upgrade pip
pip install -r requirements.txt
pytest -v
