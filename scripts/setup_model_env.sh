#!/usr/bin/env bash
# Creates or activates a model-specific virtual environment.
#
# Usage:
#   source scripts/setup_model_env.sh <model>
#
# Examples:
#   source scripts/setup_model_env.sh ttm
#   source scripts/setup_model_env.sh sundial
#
# Available models:
#   - Optional dependency groups in pyproject.toml (e.g., ttm, sundial, moirai)
#   - timegrad, which is not a dependency group: it needs Python 3.11 and
#     pandas<2, so its packages are listed in scripts/requirements-timegrad.txt
#     and the project is put on the environment's path instead of installed.
#   - AutoGluon-backed model aliases:
#       autogluon, chronos2, tide, deepar, patchtst, tft, naive_baseline, statistical, gbm
#     These all resolve to the shared .venvs/autogluon environment.
#   - Darts-backed model aliases:
#       darts, tsmixer
#     These resolve to the shared .venvs/darts environment.

MODEL="${1:?Usage: source scripts/setup_model_env.sh <model>}"
REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || { echo "Error: Must be run from within a git repository"; return 1 2>/dev/null || exit 1; }
VENVS_DIR="${REPO_ROOT}/.venvs"

is_autogluon_alias() {
    case "${1}" in
        autogluon|chronos2|tide|deepar|patchtst|tft|naive_baseline|statistical|gbm) return 0 ;;
        *) return 1 ;;
    esac
}

is_darts_alias() {
    case "${1}" in
        darts|tsmixer) return 0 ;;
        *) return 1 ;;
    esac
}

if is_autogluon_alias "${MODEL}"; then
    VENV_NAME="autogluon"
    DEP_GROUP="autogluon"
elif is_darts_alias "${MODEL}"; then
    VENV_NAME="darts"
    DEP_GROUP="darts"
else
    VENV_NAME="${MODEL}"
    DEP_GROUP="${MODEL}"
fi

VENV_PATH="${VENVS_DIR}/${VENV_NAME}"

# Model-specific Python version overrides
# Most models use 3.12; some need older versions for dependency compatibility.
case "${DEP_GROUP}" in
    timegrad) PYTHON_VERSION="3.11" ;;  # pytorchts requires pandas<2.0 (no 3.12 wheel)
    *)        PYTHON_VERSION="3.12" ;;
esac

# Models whose packages come from a requirements file, not from a dependency
# group in pyproject.toml, because the project cannot be installed alongside
# them. The repository is put on the environment's path instead.
case "${DEP_GROUP}" in
    timegrad) REQUIREMENTS_FILE="${REPO_ROOT}/scripts/requirements-timegrad.txt" ;;
    *)        REQUIREMENTS_FILE="" ;;
esac

# Find the required Python version
if command -v "python${PYTHON_VERSION}" &>/dev/null; then
    PYTHON_CMD="python${PYTHON_VERSION}"
elif [ "${PYTHON_VERSION}" = "3.12" ] && [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
    PYTHON_CMD="${REPO_ROOT}/.venv/bin/python"
elif command -v uv &>/dev/null && UV_PYTHON_PATH="$(uv python find --no-project "${PYTHON_VERSION}" 2>/dev/null)"; then
    # No pythonX.Y on PATH, but uv knows one (e.g. after `uv python install X.Y`).
    PYTHON_CMD="${UV_PYTHON_PATH}"
else
    echo "Error: Python ${PYTHON_VERSION} not found (required for ${MODEL} / ${DEP_GROUP})."
    echo "Install python${PYTHON_VERSION}, for example with one of:"
    echo "  uv python install ${PYTHON_VERSION}"
    echo "  brew install python@${PYTHON_VERSION}"
    return 1 2>/dev/null || exit 1
fi

echo "Using Python: ${PYTHON_CMD} ($(${PYTHON_CMD} --version 2>&1))"

# Put the repository on the active environment's path, for environments that
# cannot install the project. A .pth file in site-packages does what the
# editable install does for the other environments.
add_repo_to_env_path() {
    local site_packages
    site_packages="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" || return 1
    echo "${REPO_ROOT}" > "${site_packages}/glucofoundry-repo.pth" || return 1
    echo "Put ${REPO_ROOT} on the environment's path (${site_packages}/glucofoundry-repo.pth)."
}

install_model_dependencies() {
    if [ -n "${REQUIREMENTS_FILE}" ]; then
        echo "Installing ${DEP_GROUP} packages from ${REQUIREMENTS_FILE} (the project itself is not installed)..."
        pip install -r "${REQUIREMENTS_FILE}" || return 1
        add_repo_to_env_path || return 1
        return 0
    fi

    if [ "${DEP_GROUP}" = "moment" ]; then
        echo "Installing project with [moment] dependencies..."
        if pip install -e ".[moment]"; then
            return 0
        fi

        # Fallback for environments where momentfm dependency resolution fails.
        # Keep project dependencies editable, then install momentfm without
        # re-resolving the full dependency graph.
        echo "Standard [moment] install failed. Applying momentfm fallback..."
        pip install -e . || return 1
        pip install --no-deps momentfm || return 1
        return 0
    fi

    echo "Installing project with [${DEP_GROUP}] dependencies..."
    pip install -e ".[${DEP_GROUP}]" || return 1

    if [ "${DEP_GROUP}" = "moirai" ]; then
        # uni2ts pins torch<2.5, but those wheels lack kernels for newer GPU
        # architectures (e.g. Blackwell / sm_120 -> "CUDA error: no kernel image
        # is available for execution on the device"). On Linux x86_64, override
        # with a *pinned* CUDA 12.8 torch (the version validated against the
        # nocturnal sweeps) so the venv stays reproducible; uni2ts/moirai run
        # fine against it and cu128 wheels still cover older archs (sm_70+).
        # Bump MOIRAI_CU128_TORCH when a newer validated build is needed.
        # Other platforms (e.g. macOS) have no cu128 wheels, so keep the torch
        # the [moirai] extra already installed there.
        # MOIRAI_TORCH_INDEX_URL picks another build of the same torch version;
        # CI has no GPU and sets it to the CPU index.
        MOIRAI_CU128_TORCH="torch==2.11.0"
        MOIRAI_TORCH_INDEX_URL="${MOIRAI_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
        if [ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "x86_64" ]; then
            echo "Installing pinned ${MOIRAI_CU128_TORCH} from ${MOIRAI_TORCH_INDEX_URL} for the moirai venv..."
            pip install "${MOIRAI_CU128_TORCH}" \
                --index-url "${MOIRAI_TORCH_INDEX_URL}" || return 1
        else
            echo "Skipping cu128 torch override on $(uname -s)/$(uname -m) (no cu128 wheels); keeping the [moirai] extra's torch."
        fi
    fi
}

# Validate model name exists in pyproject.toml [project.optional-dependencies],
# or has a requirements file of its own.
OPT_DEPS=$(sed -n '/^\[project.optional-dependencies\]/,/^\[/p' "${REPO_ROOT}/pyproject.toml" 2>/dev/null | tail -n +2)
if [ -n "${REQUIREMENTS_FILE}" ]; then
    if [ ! -f "${REQUIREMENTS_FILE}" ]; then
        echo "Error: ${REQUIREMENTS_FILE} not found (required for ${MODEL})."
        return 1 2>/dev/null || exit 1
    fi
elif ! echo "${OPT_DEPS}" | grep -qF "${DEP_GROUP} = ["; then
    echo "Error: Model '${MODEL}' resolved to dependency group '${DEP_GROUP}', which is not found in pyproject.toml [project.optional-dependencies]"
    echo "Available models:"
    echo "${OPT_DEPS}" | grep -F ' = [' | sed 's/ = \[.*//'
    echo "timegrad"
    echo ""
    echo "AutoGluon aliases (all use .venvs/autogluon):"
    echo "  chronos2 tide deepar patchtst tft naive_baseline statistical gbm"
    echo "Darts aliases (all use .venvs/darts):"
    echo "  tsmixer"
    return 1 2>/dev/null || exit 1
fi

if [ ! -d "${VENV_PATH}" ]; then
    if [ "${MODEL}" = "${VENV_NAME}" ]; then
        echo "Creating new venv for '${MODEL}' at ${VENV_PATH}..."
    else
        echo "Creating shared '${VENV_NAME}' venv for model '${MODEL}' at ${VENV_PATH}..."
    fi

    # Try venv first, fall back to virtualenv if ensurepip not available
    if ${PYTHON_CMD} -m venv "${VENV_PATH}" 2>/dev/null; then
        echo "Created environment using venv"
    elif command -v virtualenv &>/dev/null; then
        echo "venv failed (python3-venv not installed), using virtualenv..."
        virtualenv -p "${PYTHON_CMD}" "${VENV_PATH}" || {
            echo "Error: Failed to create virtual environment with virtualenv"
            return 1 2>/dev/null || exit 1
        }
    else
        echo "Error: Failed to create virtual environment."
        echo "venv requires python3-venv package, and virtualenv is not installed."
        echo ""
        echo "Options:"
        echo "  1. Install virtualenv: pip install virtualenv"
        echo "  2. Ask admin to install: sudo apt install python3.12-venv"
        echo "  3. Use conda: conda create -n ${VENV_NAME} python=${PYTHON_VERSION} && conda activate ${VENV_NAME} && pip install -e '.[${DEP_GROUP}]'"
        return 1 2>/dev/null || exit 1
    fi

    source "${VENV_PATH}/bin/activate"
    pip install --upgrade pip
    install_model_dependencies || {
        echo "Error: Failed to install dependencies"
        return 1 2>/dev/null || exit 1
    }
    echo ""
    if [ "${MODEL}" = "${VENV_NAME}" ]; then
        echo "Done! Environment '${VENV_NAME}' is ready and activated."
    else
        echo "Done! Shared environment '${VENV_NAME}' is ready and activated for model '${MODEL}'."
    fi
elif [ ! -f "${VENV_PATH}/bin/activate" ]; then
    # Directory exists but is broken (no activate script)
    echo "Warning: Found broken venv at ${VENV_PATH} (missing activate script)"
    echo "Removing and recreating..."
    rm -rf "${VENV_PATH}"
    # Re-run this script to create fresh
    source "${REPO_ROOT}/scripts/setup_model_env.sh" "${MODEL}"
    return $? 2>/dev/null || exit $?
else
    source "${VENV_PATH}/bin/activate"
    if [ "${MODEL}" = "${VENV_NAME}" ]; then
        echo "Activated existing '${VENV_NAME}' environment."
    else
        echo "Activated existing shared '${VENV_NAME}' environment for model '${MODEL}'."
    fi
    if [ -n "${REQUIREMENTS_FILE}" ]; then
        echo "To reinstall deps: pip install -r ${REQUIREMENTS_FILE}"
    elif [ "${DEP_GROUP}" = "moment" ]; then
        echo "To reinstall deps: pip install -e '.[moment]' (fallback: pip install -e . && pip install --no-deps momentfm)"
    else
        echo "To reinstall deps: pip install -e '.[${DEP_GROUP}]'"
    fi
fi

echo "Python: $(which python)"
