#!/usr/bin/env bash
# Create and configure the conda environment for SPOMICS Voronoi Decomposition.
# Usage:  bash setup_venv.sh
set -euo pipefail

ENV_NAME="spomics_voronoi"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if conda env list | grep -q "^${ENV_NAME} "; then
    echo "Conda environment '${ENV_NAME}' already exists."
else
    echo "Creating conda environment '${ENV_NAME}' with Python 3.11..."
    conda create -n "${ENV_NAME}" python=3.11 -y
fi

CONDA_PYTHON="$(conda info --base)/envs/${ENV_NAME}/bin/python"
CONDA_PIP="$(conda info --base)/envs/${ENV_NAME}/bin/pip"

echo "Installing project and dependencies..."
"${CONDA_PIP}" install -e ".[notebook,dev]"

echo "Registering Jupyter kernel..."
"${CONDA_PYTHON}" -m ipykernel install --user --name "${ENV_NAME}" --display-name "SPOMICS Voronoi"

echo ""
echo "Done! Activate with:"
echo "  conda activate ${ENV_NAME}"
echo "Run tests with:"
echo "  pytest tests/ -v"
echo "Execute the demo notebook with:"
echo "  jupyter nbconvert --to notebook --execute notebooks/01_simulation_demo.ipynb --output 01_simulation_demo_executed.ipynb"
