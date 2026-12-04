# NLSQ Package Makefile
# ======================
# GPU-Accelerated Nonlinear Least Squares Curve Fitting
# Built on JAX for datasets up to 100M+ points

.PHONY: help install dev install-dev install-all install-jax-gpu install-jax-gpu-cuda12 install-jax-gpu-cuda13 gpu-check gpu-diagnose env-info \
        test test-fast test-slow test-parallel test-all-parallel test-all-parallell test-coverage \
        test-memory test-cache test-diagnostics test-recovery test-validation \
        test-cpu test-debug test-large test-modules test-comprehensive \
        clean clean-all clean-pyc clean-build clean-test clean-examples clean-venv \
        format lint type-check check quick docs build publish info version \
        benchmark benchmark-large security-check pre-commit-all validate-install validate publish-test debug-modules \
        verify verify-fast install-hooks \
        conda-install-tools conda-build conda-upload

# ===================
# Configuration
# ===================
PYTHON := python
PYTEST := pytest
PACKAGE_NAME := nlsq
SRC_DIR := nlsq
TEST_DIR := tests
DOCS_DIR := docs
VENV := .venv
# The publish and clean-venv prompts need bash (`read -n`, `[[ ]]`)
SHELL := bash

# ===================
# Platform detection
# ===================
UNAME_S := $(shell uname -s 2>/dev/null || echo "Windows")
ifeq ($(UNAME_S),Linux)
    PLATFORM := linux
else ifeq ($(UNAME_S),Darwin)
    PLATFORM := macos
else
    PLATFORM := windows
endif

# ===================
# Headless Qt (GUI tests)
# ===================
# Linux boxes with no X server (CI runners, SSH sessions, containers) hit an
# immediate SIGABRT the instant a QApplication is created, because Qt's
# default "xcb" platform plugin requires a display (see
# .github/workflows/ci.yml for the matching CI-side fix). Force the offscreen
# platform only when no display is actually available, so real desktop use
# (Linux with X11/Wayland, macOS, Windows) is untouched.
ifeq ($(PLATFORM),linux)
    HAS_DISPLAY := $(shell [ -n "$$DISPLAY$$WAYLAND_DISPLAY" ] && echo 1)
    ifndef HAS_DISPLAY
        export QT_QPA_PLATFORM := offscreen
    endif
endif

# ===================
# Package manager detection (prioritize uv > conda/mamba > pip)
# ===================
UV_AVAILABLE := $(shell command -v uv 2>/dev/null)
CONDA_PREFIX := $(shell echo $$CONDA_PREFIX)
MAMBA_AVAILABLE := $(shell command -v mamba 2>/dev/null)

ifdef UV_AVAILABLE
    PKG_MANAGER := uv
    PIP := uv pip
    UNINSTALL_CMD := uv pip uninstall -y
    INSTALL_CMD := uv pip install
    RUN_CMD := uv run
else ifdef CONDA_PREFIX
    ifdef MAMBA_AVAILABLE
        PKG_MANAGER := mamba (using pip for JAX)
    else
        PKG_MANAGER := conda (using pip for JAX)
    endif
    PIP := pip
    UNINSTALL_CMD := pip uninstall -y
    INSTALL_CMD := pip install
    RUN_CMD :=
else
    PKG_MANAGER := pip
    PIP := pip
    UNINSTALL_CMD := pip uninstall -y
    INSTALL_CMD := pip install
    RUN_CMD :=
endif

# GPU installation packages (system CUDA - uses -local suffix)
ifeq ($(PLATFORM),linux)
    JAX_GPU_CUDA13_PKG := "jax[cuda13-local]"
    JAX_GPU_CUDA12_PKG := "jax[cuda12-local]"
else
    JAX_GPU_CUDA13_PKG :=
    JAX_GPU_CUDA12_PKG :=
endif

# ===================
# Colors for output
# ===================
# A real escape character: under `SHELL := bash`, echo prints a literal \033 as text
ESC := $(shell printf '\033')
BOLD := $(ESC)[1m
RESET := $(ESC)[0m
BLUE := $(ESC)[34m
GREEN := $(ESC)[32m
YELLOW := $(ESC)[33m
RED := $(ESC)[31m
CYAN := $(ESC)[36m

# Default target
.DEFAULT_GOAL := help

# ===================
# Help target
# ===================
help:
	@echo "$(BOLD)$(BLUE)NLSQ Development Commands$(RESET)"
	@echo ""
	@echo "$(BOLD)Usage:$(RESET) make $(CYAN)<target>$(RESET)"
	@echo ""
	@echo "$(BOLD)$(GREEN)ENVIRONMENT$(RESET)"
	@echo "  $(CYAN)env-info$(RESET)         Show detailed environment information"
	@echo "  $(CYAN)info$(RESET)             Show project and environment info"
	@echo "  $(CYAN)version$(RESET)          Show package version"
	@echo "  $(CYAN)validate-install$(RESET) Validate that all modules can be imported"
	@echo ""
	@echo "$(BOLD)$(GREEN)INSTALLATION$(RESET)"
	@echo "  $(CYAN)install$(RESET)          Install package in editable mode (CPU-only JAX)"
	@echo "  $(CYAN)dev$(RESET)              Install dev dependencies + pre-commit hooks"
	@echo "  $(CYAN)install-dev$(RESET)      Same as dev"
	@echo "  $(CYAN)install-all$(RESET)      Same as dev (gui extra + dev/bench groups)"
	@echo ""
	@echo "$(BOLD)$(GREEN)GPU COMMANDS (System CUDA)$(RESET)"
	@echo "  $(CYAN)install-jax-gpu$(RESET)         Auto-detect system CUDA and install JAX (Linux only)"
	@echo "  $(CYAN)install-jax-gpu-cuda13$(RESET)  Install JAX with system CUDA 13 (requires CUDA 13.x installed)"
	@echo "  $(CYAN)install-jax-gpu-cuda12$(RESET)  Install JAX with system CUDA 12 (requires CUDA 12.x installed)"
	@echo "  $(CYAN)gpu-check$(RESET)               Check GPU availability and CUDA setup"
	@echo "  $(CYAN)gpu-diagnose$(RESET)            Diagnose common GPU issues (plugin conflicts, version mismatches)"
	@echo "  $(CYAN)env-info$(RESET)                Show detailed environment information"
	@echo ""
	@echo "$(BOLD)$(GREEN)TESTING$(RESET)"
	@echo "  $(CYAN)test$(RESET)             Run all tests"
	@echo "  $(CYAN)test-fast$(RESET)        Run tests excluding slow tests (-m 'not slow')"
	@echo "  $(CYAN)test-slow$(RESET)        Run only slow optimization tests"
	@echo "  $(CYAN)test-parallel$(RESET)    Run tests in parallel (-n 2)"
	@echo "  $(CYAN)test-all-parallel$(RESET) Run all tests in parallel"
	@echo "  $(CYAN)test-coverage$(RESET)    Run tests with coverage report"
	@echo "  $(CYAN)test-cpu$(RESET)         Run tests with CPU backend"
	@echo "  $(CYAN)test-debug$(RESET)       Run slow tests with debug logging"
	@echo "  $(CYAN)test-large$(RESET)       Run large dataset feature tests"
	@echo "  $(CYAN)test-modules$(RESET)     Run tests for specific modules"
	@echo "  $(CYAN)test-comprehensive$(RESET) Run comprehensive test suite"
	@echo "  $(CYAN)test-memory$(RESET)      Run tests matching 'memory'"
	@echo "  $(CYAN)test-cache$(RESET)       Run tests matching 'cache'"
	@echo "  $(CYAN)test-diagnostics$(RESET) Run tests/diagnostics/"
	@echo "  $(CYAN)test-recovery$(RESET)    Run tests matching 'recovery'"
	@echo "  $(CYAN)test-validation$(RESET)  Run tests matching 'validat'"
	@echo ""
	@echo "$(BOLD)$(GREEN)CODE QUALITY$(RESET)"
	@echo "  $(CYAN)format$(RESET)           Format code with ruff"
	@echo "  $(CYAN)lint$(RESET)             Run linting checks (ruff)"
	@echo "  $(CYAN)type-check$(RESET)       Run type checking (mypy)"
	@echo "  $(CYAN)check$(RESET)            Run all checks (lint + type-check)"
	@echo "  $(CYAN)quick$(RESET)            Fast iteration: format + fast tests"
	@echo "  $(CYAN)security-check$(RESET)   Run security analysis with bandit"
	@echo "  $(CYAN)pre-commit-all$(RESET)   Run all pre-commit hooks"
	@echo ""
	@echo "$(BOLD)$(GREEN)PRE-PUSH VERIFICATION$(RESET)"
	@echo "  $(CYAN)verify$(RESET)           Run FULL local CI (lint + type + tests) - use before push"
	@echo "  $(CYAN)verify-fast$(RESET)      Quick verification (lint + type + fast tests)"
	@echo "  $(CYAN)install-hooks$(RESET)    Install pre-commit hooks"
	@echo ""
	@echo "$(BOLD)$(GREEN)DOCUMENTATION$(RESET)"
	@echo "  $(CYAN)docs$(RESET)             Build documentation with Sphinx"
	@echo ""
	@echo "$(BOLD)$(GREEN)BUILD & PUBLISH$(RESET)"
	@echo "  $(CYAN)build$(RESET)            Build distribution packages"
	@echo "  $(CYAN)validate$(RESET)         Check built distributions with twine"
	@echo "  $(CYAN)publish$(RESET)          Publish to PyPI (requires credentials)"
	@echo "  $(CYAN)publish-test$(RESET)     Publish to TestPyPI"
	@echo ""
	@echo "$(BOLD)$(GREEN)BENCHMARKS$(RESET)"
	@echo "  $(CYAN)benchmark$(RESET)        Run performance benchmarks"
	@echo "  $(CYAN)benchmark-large$(RESET)  Run large dataset benchmarks"
	@echo ""
	@echo "$(BOLD)$(GREEN)CLEANUP$(RESET)"
	@echo "  $(CYAN)clean$(RESET)            Remove build artifacts and caches"
	@echo "  $(CYAN)clean-all$(RESET)        Deep clean of all caches"
	@echo "  $(CYAN)clean-pyc$(RESET)        Remove Python file artifacts"
	@echo "  $(CYAN)clean-build$(RESET)      Remove build artifacts"
	@echo "  $(CYAN)clean-test$(RESET)       Remove test and coverage artifacts"
	@echo "  $(CYAN)clean-examples$(RESET)   Remove files generated by running examples/ (examples/outputs)"
	@echo "  $(CYAN)clean-venv$(RESET)       Remove virtual environment (use with caution)"
	@echo ""
	@echo "$(BOLD)Environment Detection:$(RESET)"
	@echo "  Platform: $(PLATFORM)"
	@echo "  Package manager: $(PKG_MANAGER)"
	@echo ""

# ===================
# Installation targets
# ===================
install:
	@echo "$(BOLD)$(BLUE)Installing $(PACKAGE_NAME) in editable mode...$(RESET)"
	@$(INSTALL_CMD) -e .
	@echo "$(BOLD)$(GREEN)✓ Package installed!$(RESET)"

dev: install-dev  ## Alias for install-dev (referenced in CLAUDE.md)

install-dev:
	@echo "$(BOLD)$(BLUE)Installing development dependencies (gui extra + dev/bench groups)...$(RESET)"
ifeq ($(PKG_MANAGER),uv)
	@uv sync --extra gui --group bench
else
	@echo "Using pip: '--group' requires pip >= 25.1"
	@pip install -e ".[gui]" --group dev --group bench
endif
	@$(RUN_CMD) pre-commit install || echo "$(YELLOW)Warning: git hooks not installed (see the error above)$(RESET)"
	@echo "$(BOLD)$(GREEN)✓ Dev dependencies installed!$(RESET)"

install-all:
	@echo "$(BOLD)$(BLUE)Installing ALL dependencies (gui extra + dev/bench groups)...$(RESET)"
ifeq ($(PKG_MANAGER),uv)
	@uv sync --extra gui --group bench
else
	@echo "Using pip: '--group' requires pip >= 25.1"
	@pip install -e ".[gui]" --group dev --group bench
endif
	@$(RUN_CMD) pre-commit install || echo "$(YELLOW)Warning: git hooks not installed (see the error above)$(RESET)"
	@echo "$(BOLD)$(GREEN)✓ All dependencies installed!$(RESET)"

# ===================
# GPU installation (System CUDA)
# ===================

# Auto-detect system CUDA version and install matching JAX package
install-jax-gpu:
	@echo "$(BOLD)$(BLUE)Installing JAX with GPU support (system CUDA auto-detect)...$(RESET)"
	@echo "============================================================"
	@echo "Platform: $(PLATFORM)"
	@echo "Package manager: $(PKG_MANAGER)"
	@echo ""
ifeq ($(PLATFORM),linux)
	@# Step 1: Detect system CUDA version
	@CUDA_VERSION=$$(nvcc --version 2>/dev/null | grep -oP 'release \K[0-9]+' | head -1); \
	if [ -z "$$CUDA_VERSION" ]; then \
		echo "$(RED)Error: nvcc not found - CUDA toolkit not installed or not in PATH$(RESET)"; \
		echo ""; \
		echo "Please install CUDA toolkit:"; \
		echo "  Ubuntu/Debian: sudo apt install nvidia-cuda-toolkit"; \
		echo "  Or download from: https://developer.nvidia.com/cuda-downloads"; \
		echo ""; \
		echo "After installation, ensure nvcc is in PATH:"; \
		echo "  export PATH=/usr/local/cuda/bin:\$$PATH"; \
		exit 1; \
	fi; \
	CUDA_FULL=$$(nvcc --version 2>/dev/null | grep -oP 'release \K[0-9]+\.[0-9]+'); \
	echo "Detected system CUDA version: $$CUDA_FULL (major: $$CUDA_VERSION)"; \
	echo ""; \
	\
	# Step 2: Detect GPU SM version \
	SM_VERSION=$$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.'); \
	SM_DISPLAY=$$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1); \
	GPU_NAME=$$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1); \
	if ! echo "$$SM_VERSION" | grep -qE '^[0-9]+$$'; then \
		echo "$(RED)Error: Could not detect GPU (nvidia-smi failed: $${SM_VERSION:-no output})$(RESET)"; \
		echo "Run 'nvidia-smi' to check driver/GPU state."; \
		exit 1; \
	fi; \
	echo "Detected GPU: $$GPU_NAME (SM $$SM_DISPLAY)"; \
	echo ""; \
	\
	# Step 3: Validate compatibility and install \
	if [ "$$CUDA_VERSION" = "13" ]; then \
		if [ "$$SM_VERSION" -ge 75 ]; then \
			echo "Compatibility: System CUDA 13 + GPU SM $$SM_DISPLAY = Compatible"; \
			echo "Installing: $(JAX_GPU_CUDA13_PKG)"; \
			$(MAKE) install-jax-gpu-cuda13; \
		else \
			echo "$(RED)Error: GPU SM $$SM_DISPLAY does not support CUDA 13 (requires SM >= 7.5)$(RESET)"; \
			echo "Your GPU requires CUDA 12. Please install CUDA 12.x toolkit."; \
			exit 1; \
		fi; \
	elif [ "$$CUDA_VERSION" = "12" ]; then \
		if [ "$$SM_VERSION" -ge 52 ]; then \
			echo "Compatibility: System CUDA 12 + GPU SM $$SM_DISPLAY = Compatible"; \
			echo "Installing: $(JAX_GPU_CUDA12_PKG)"; \
			$(MAKE) install-jax-gpu-cuda12; \
		else \
			echo "$(RED)Error: GPU SM $$SM_DISPLAY too old (requires SM >= 5.2)$(RESET)"; \
			echo "Kepler and older GPUs are not supported by JAX 0.8+"; \
			exit 1; \
		fi; \
	else \
		echo "$(RED)Error: CUDA $$CUDA_VERSION not supported by JAX 0.8+$(RESET)"; \
		echo "JAX requires CUDA 12.x or 13.x"; \
		echo "Please upgrade your CUDA installation."; \
		exit 1; \
	fi
else
	@echo "$(YELLOW)Error: GPU acceleration only available on Linux$(RESET)"
	@echo "  Current platform: $(PLATFORM)"
	@echo "  Keeping CPU-only installation"
	@echo ""
	@echo "Platform support:"
	@echo "  - Linux + NVIDIA GPU + System CUDA: Full GPU acceleration"
	@echo "  - Windows WSL2: Experimental (use Linux wheels)"
	@echo "  - macOS: CPU-only (no NVIDIA GPU support)"
	@echo "  - Windows native: CPU-only (no pre-built wheels)"
	@exit 1
endif

# CUDA 13 installation (requires system CUDA 13.x)
install-jax-gpu-cuda13:
	@echo "$(BOLD)$(BLUE)Installing JAX with system CUDA 13...$(RESET)"
	@echo "======================================"
	@echo "Platform: $(PLATFORM)"
	@echo "Package manager: $(PKG_MANAGER)"
	@echo ""
ifeq ($(PLATFORM),linux)
	@# Validate system CUDA 13.x is installed
	@CUDA_VERSION=$$(nvcc --version 2>/dev/null | grep -oP 'release \K[0-9]+' | head -1); \
	CUDA_FULL=$$(nvcc --version 2>/dev/null | grep -oP 'release \K[0-9]+\.[0-9]+'); \
	if [ -z "$$CUDA_VERSION" ]; then \
		echo "$(RED)Error: nvcc not found - CUDA toolkit not installed$(RESET)"; \
		exit 1; \
	elif [ "$$CUDA_VERSION" != "13" ]; then \
		echo "$(RED)Error: System CUDA $$CUDA_FULL detected, but CUDA 13.x required$(RESET)"; \
		echo "Either:"; \
		echo "  1. Install CUDA 13.x toolkit"; \
		echo "  2. Use: make install-jax-gpu-cuda12 (if you have CUDA 12.x)"; \
		exit 1; \
	fi; \
	echo "System CUDA: $$CUDA_FULL"
	@# Validate GPU supports CUDA 13 (SM >= 7.5)
	@SM_VERSION=$$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.'); \
	SM_DISPLAY=$$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1); \
	if ! echo "$$SM_VERSION" | grep -qE '^[0-9]+$$'; then \
		echo "$(RED)Error: Could not detect GPU (nvidia-smi failed: $${SM_VERSION:-no output})$(RESET)"; \
		echo "Run 'nvidia-smi' to check driver/GPU state."; \
		exit 1; \
	elif [ "$$SM_VERSION" -lt 75 ]; then \
		echo "$(RED)Error: GPU SM $$SM_DISPLAY does not support CUDA 13$(RESET)"; \
		echo "CUDA 13 requires SM >= 7.5 (Turing or newer)"; \
		echo "Your GPU requires: make install-jax-gpu-cuda12"; \
		exit 1; \
	fi; \
	echo "GPU SM version: $$SM_DISPLAY (compatible with CUDA 13)"
	@echo ""
	@echo "Step 1/3: Removing incompatible CUDA plugins..."
	@$(UNINSTALL_CMD) jax-cuda12-plugin jax-cuda12-pjrt jax-cuda13-plugin jax-cuda13-pjrt 2>/dev/null || true
	@echo ""
	@echo "Step 2/3: Removing old jax/jaxlib (prevents version mismatch)..."
	@$(UNINSTALL_CMD) jax jaxlib 2>/dev/null || true
	@echo ""
	@echo "Step 3/3: Installing JAX with system CUDA 13..."
	@echo "Command: $(INSTALL_CMD) $(JAX_GPU_CUDA13_PKG)"
	@$(INSTALL_CMD) $(JAX_GPU_CUDA13_PKG)
	@echo ""
	@# Verify no conflicting plugin remains
	@PKGS=$$($(PIP) list) || { echo "$(RED)Error: '$(PIP) list' failed; cannot check for plugin conflicts$(RESET)"; exit 1; }; \
	if echo "$$PKGS" | grep -q "jax-cuda12-plugin"; then \
		echo "$(RED)Warning: cuda12 plugin still present after cuda13 install$(RESET)"; \
		echo "  Run: $(UNINSTALL_CMD) jax-cuda12-plugin jax-cuda12-pjrt"; \
	fi
	@$(MAKE) gpu-check
	@$(RUN_CMD) $(PYTHON) -c "import sys, jax; sys.exit(0 if any('cuda' in str(d).lower() for d in jax.devices()) else'Error: JAX does not see a GPU. Run: make gpu-diagnose')"
	@echo ""
	@echo "$(BOLD)$(GREEN)JAX GPU support installed successfully$(RESET)"
	@echo "  Package: $(JAX_GPU_CUDA13_PKG)"
	@echo "  Uses: System CUDA 13.x installation"
else
	@echo "$(RED)Error: CUDA 13 GPU acceleration only available on Linux$(RESET)"
	@exit 1
endif

# CUDA 12 installation (requires system CUDA 12.x)
install-jax-gpu-cuda12:
	@echo "$(BOLD)$(BLUE)Installing JAX with system CUDA 12...$(RESET)"
	@echo "======================================"
	@echo "Platform: $(PLATFORM)"
	@echo "Package manager: $(PKG_MANAGER)"
	@echo ""
ifeq ($(PLATFORM),linux)
	@# Validate system CUDA 12.x is installed
	@CUDA_VERSION=$$(nvcc --version 2>/dev/null | grep -oP 'release \K[0-9]+' | head -1); \
	CUDA_FULL=$$(nvcc --version 2>/dev/null | grep -oP 'release \K[0-9]+\.[0-9]+'); \
	if [ -z "$$CUDA_VERSION" ]; then \
		echo "$(RED)Error: nvcc not found - CUDA toolkit not installed$(RESET)"; \
		exit 1; \
	elif [ "$$CUDA_VERSION" != "12" ]; then \
		echo "$(RED)Error: System CUDA $$CUDA_FULL detected, but CUDA 12.x required$(RESET)"; \
		echo "Either:"; \
		echo "  1. Install CUDA 12.x toolkit"; \
		echo "  2. Use: make install-jax-gpu-cuda13 (if you have CUDA 13.x and SM >= 7.5)"; \
		exit 1; \
	fi; \
	echo "System CUDA: $$CUDA_FULL"
	@# Validate GPU supports CUDA 12 (SM >= 5.2)
	@SM_VERSION=$$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.'); \
	SM_DISPLAY=$$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1); \
	if ! echo "$$SM_VERSION" | grep -qE '^[0-9]+$$'; then \
		echo "$(RED)Error: Could not detect GPU (nvidia-smi failed: $${SM_VERSION:-no output})$(RESET)"; \
		echo "Run 'nvidia-smi' to check driver/GPU state."; \
		exit 1; \
	elif [ "$$SM_VERSION" -lt 52 ]; then \
		echo "$(RED)Error: GPU SM $$SM_DISPLAY too old$(RESET)"; \
		echo "CUDA 12 requires SM >= 5.2 (Maxwell or newer)"; \
		echo "Kepler and older GPUs are not supported."; \
		exit 1; \
	fi; \
	echo "GPU SM version: $$SM_DISPLAY (compatible with CUDA 12)"
	@echo ""
	@echo "Step 1/3: Removing incompatible CUDA plugins..."
	@$(UNINSTALL_CMD) jax-cuda12-plugin jax-cuda12-pjrt jax-cuda13-plugin jax-cuda13-pjrt 2>/dev/null || true
	@echo ""
	@echo "Step 2/3: Removing old jax/jaxlib (prevents version mismatch)..."
	@$(UNINSTALL_CMD) jax jaxlib 2>/dev/null || true
	@echo ""
	@echo "Step 3/3: Installing JAX with system CUDA 12..."
	@echo "Command: $(INSTALL_CMD) $(JAX_GPU_CUDA12_PKG)"
	@$(INSTALL_CMD) $(JAX_GPU_CUDA12_PKG)
	@echo ""
	@# Verify no conflicting plugin remains
	@PKGS=$$($(PIP) list) || { echo "$(RED)Error: '$(PIP) list' failed; cannot check for plugin conflicts$(RESET)"; exit 1; }; \
	if echo "$$PKGS" | grep -q "jax-cuda13-plugin"; then \
		echo "$(RED)Warning: cuda13 plugin still present after cuda12 install$(RESET)"; \
		echo "  Run: $(UNINSTALL_CMD) jax-cuda13-plugin jax-cuda13-pjrt"; \
	fi
	@$(MAKE) gpu-check
	@$(RUN_CMD) $(PYTHON) -c "import sys, jax; sys.exit(0 if any('cuda' in str(d).lower() for d in jax.devices()) else'Error: JAX does not see a GPU. Run: make gpu-diagnose')"
	@echo ""
	@echo "$(BOLD)$(GREEN)JAX GPU support installed successfully$(RESET)"
	@echo "  Package: $(JAX_GPU_CUDA12_PKG)"
	@echo "  Uses: System CUDA 12.x installation"
else
	@echo "$(RED)Error: CUDA 12 GPU acceleration only available on Linux$(RESET)"
	@exit 1
endif

# ===================
# GPU verification
# ===================
gpu-check:
	@echo "$(BOLD)$(BLUE)Checking GPU Configuration...$(RESET)"
	@echo "============================="
	@$(RUN_CMD) $(PYTHON) -c "\
import jax; \
print(f'JAX version: {jax.__version__}'); \
print(f'JAX backend: {jax.default_backend()}'); \
devices = jax.devices(); \
print(f'Devices: {devices}'); \
gpu_count = sum(1 for d in devices if 'cuda' in str(d).lower()); \
print(f'GPU detected: {gpu_count} device(s)') if gpu_count else print('No GPU detected - using CPU')"

gpu-diagnose:
	@echo "$(BOLD)$(BLUE)GPU Diagnostics$(RESET)"
	@echo "==============="
	@echo ""
	@echo "1. Installed JAX/CUDA packages:"
	@if PKGS=$$($(PIP) list); then \
		echo "$$PKGS" | grep -iE "^(jax|cuda)" || echo "  (none found)"; \
		echo ""; \
		echo "2. Plugin conflict check:"; \
		HAS12=$$(echo "$$PKGS" | grep -c "jax-cuda12-plugin"); \
		HAS13=$$(echo "$$PKGS" | grep -c "jax-cuda13-plugin"); \
		if [ "$$HAS12" -gt 0 ] && [ "$$HAS13" -gt 0 ]; then \
			echo "  $(RED)CONFLICT: Both cuda12 and cuda13 plugins installed!$(RESET)"; \
			echo "  Fix: make install-jax-gpu (will clean and reinstall)"; \
		elif [ "$$HAS12" -gt 0 ] || [ "$$HAS13" -gt 0 ]; then \
			echo "  $(GREEN)OK: Single plugin set installed$(RESET)"; \
		else \
			echo "  No CUDA plugins installed (CPU-only mode)"; \
		fi; \
	else \
		echo "  $(RED)Error: '$(PIP) list' failed; plugin conflict check skipped$(RESET)"; \
	fi
	@echo ""
	@echo "3. Version match check:"
	@$(RUN_CMD) $(PYTHON) -c "\
import importlib.metadata as md; \
vers = {d.metadata['Name'].lower().replace('_', '-'): d.version for d in md.distributions()}; \
jaxlib = vers.get('jaxlib'); \
print('  jaxlib:', jaxlib or 'not installed'); \
pkgs = ('jax-cuda12-plugin', 'jax-cuda13-plugin', 'jax-cuda12-pjrt', 'jax-cuda13-pjrt'); \
[print('  ' + p + ': ' + vers[p] + (' [OK]' if vers[p] == jaxlib else ' [MISMATCH]')) for p in pkgs if p in vers]" || echo "  (could not check)"
	@echo ""
	@echo "4. System CUDA:"
	@nvcc --version 2>/dev/null | grep "release" || echo "  nvcc not found"
	@echo ""
	@echo "5. GPU hardware:"
	@if command -v nvidia-smi >/dev/null; then \
		nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader \
			|| echo "  nvidia-smi failed (see above)"; \
	else \
		echo "  nvidia-smi not found"; \
	fi

# ===================
# Environment info (comprehensive)
# ===================
env-info:
	@echo "$(BOLD)$(BLUE)Environment Information$(RESET)"
	@echo "======================"
	@echo ""
	@echo "$(BOLD)Platform Detection:$(RESET)"
	@echo "  OS: $(UNAME_S)"
	@echo "  Platform: $(PLATFORM)"
	@echo ""
	@echo "$(BOLD)Python Environment:$(RESET)"
	@echo "  Python: $(shell $(PYTHON) --version 2>&1 || echo 'not found')"
	@echo "  Python path: $(shell which $(PYTHON) 2>/dev/null || echo 'not found')"
	@echo ""
	@echo "$(BOLD)Package Manager Detection:$(RESET)"
	@echo "  Active manager: $(PKG_MANAGER)"
ifdef UV_AVAILABLE
	@echo "  uv detected: $(UV_AVAILABLE)"
endif
ifdef CONDA_PREFIX
	@echo "  Conda environment: $(CONDA_PREFIX)"
endif
	@echo ""
	@echo "$(BOLD)GPU Support:$(RESET)"
ifeq ($(PLATFORM),linux)
	@echo "  Platform: Linux (GPU support available)"
	@echo ""
	@echo "  System CUDA:"
	@CUDA_FULL=$$(nvcc --version 2>/dev/null | grep -oP 'release \K[0-9]+\.[0-9]+'); \
	CUDA_MAJOR=$$(echo $$CUDA_FULL | cut -d'.' -f1); \
	if [ -n "$$CUDA_FULL" ]; then \
		echo "    Version: $$CUDA_FULL"; \
		echo "    nvcc path: $$(which nvcc)"; \
		if [ "$$CUDA_MAJOR" = "13" ]; then \
			echo "    JAX package: $(JAX_GPU_CUDA13_PKG)"; \
		elif [ "$$CUDA_MAJOR" = "12" ]; then \
			echo "    JAX package: $(JAX_GPU_CUDA12_PKG)"; \
		else \
			echo "    JAX package: Not supported (need CUDA 12 or 13)"; \
		fi; \
	else \
		echo "    Not found (nvcc not in PATH)"; \
		echo "    Install CUDA toolkit or add to PATH"; \
	fi
	@echo ""
	@echo "  GPU Hardware:"
	@if ! command -v nvidia-smi >/dev/null; then \
		echo "    nvidia-smi not found"; \
	elif ! GPUS=$$(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader); then \
		echo "    Not detected (nvidia-smi failed: $$GPUS)"; \
	else \
		echo "$$GPUS" | while IFS=, read -r name sm driver; do \
			sm=$${sm# }; major_minor=$${sm/./}; \
			if [ "$$major_minor" -ge 75 ]; then support="CUDA 12 and 13"; \
			elif [ "$$major_minor" -ge 52 ]; then support="CUDA 12 only"; \
			else support="Not supported"; fi; \
			echo "    Name: $$name"; \
			echo "    SM version: $$sm ($$support)"; \
			echo "    Driver: $${driver# }"; \
		done; \
	fi
	@echo ""
	@echo "  JAX Status:"
	@$(RUN_CMD) $(PYTHON) -c "\
import jax; \
print(f'    Version: {jax.__version__}'); \
print(f'    Backend: {jax.default_backend()}'); \
devices = jax.devices(); \
gpu_count = sum(1 for d in devices if 'cuda' in str(d).lower()); \
print(f'    GPU devices: {gpu_count}')" || echo "    JAX check failed (see the error above)"
else
	@echo "  Platform: $(PLATFORM) (GPU not supported)"
endif
	@echo ""
	@echo "$(BOLD)GPU Compatibility Reference:$(RESET)"
	@echo "  CUDA 13 (SM 7.5+): RTX 20xx/30xx/40xx, T4, A100, H100"
	@echo "  CUDA 12 (SM 5.2+): GTX 9xx/10xx, P100, V100, + all above"
	@echo ""
	@echo "$(BOLD)Installation Commands:$(RESET)"
	@echo "  Auto-detect:   make install-jax-gpu"
	@echo "  Force CUDA 13: make install-jax-gpu-cuda13"
	@echo "  Force CUDA 12: make install-jax-gpu-cuda12"
	@echo ""

# ===================
# Testing targets
# ===================
test:
	@echo "$(BOLD)$(BLUE)Running all tests...$(RESET)"
	$(RUN_CMD) $(PYTEST)

test-fast:
	@echo "$(BOLD)$(BLUE)Running fast tests (excluding slow)...$(RESET)"
	$(RUN_CMD) $(PYTEST) -m "not slow"
	@echo "$(BOLD)$(GREEN)✓ Fast tests passed!$(RESET)"

test-slow:
	@echo "$(BOLD)$(BLUE)Running slow optimization tests...$(RESET)"
	$(RUN_CMD) $(PYTEST) -m "slow"

test-parallel test-all-parallel: test

test-all-parallell: test-all-parallel

test-coverage:
	@echo "$(BOLD)$(BLUE)Running tests with coverage report...$(RESET)"
	$(RUN_CMD) $(PYTEST) --cov=$(PACKAGE_NAME) --cov-report=term-missing --cov-report=html --cov-report=xml
	@echo "$(BOLD)$(GREEN)✓ Coverage report generated!$(RESET)"
	@echo "View HTML report: open htmlcov/index.html"

test-cpu:
	@echo "$(BOLD)$(BLUE)Running tests with CPU backend...$(RESET)"
	NLSQ_FORCE_CPU=1 $(RUN_CMD) $(PYTEST)

test-debug:
	@echo "$(BOLD)$(BLUE)Running slow tests with debug logging...$(RESET)"
	NLSQ_DEBUG=1 $(RUN_CMD) $(PYTEST) -m "slow" -s

test-large:
	@echo "$(BOLD)$(BLUE)Running large dataset feature tests...$(RESET)"
	$(RUN_CMD) $(PYTEST) tests/streaming/test_large_dataset.py tests/streaming/test_exact_lm.py tests/core/test_sparse_jacobian.py tests/streaming/test_adaptive_hybrid_streaming.py -v

test-modules:
	@echo "$(BOLD)$(BLUE)Running module-specific tests...$(RESET)"
	$(RUN_CMD) $(PYTEST) tests/stability/ tests/core/test_init_module.py -v

test-comprehensive:
	@echo "$(BOLD)$(BLUE)Running comprehensive test suite...$(RESET)"
	$(RUN_CMD) $(PYTEST) tests/core/test_comprehensive_coverage.py tests/core/test_target_coverage.py tests/core/test_final_coverage.py -v

test-memory:
	@echo "$(BOLD)$(BLUE)Running memory tests...$(RESET)"
	$(RUN_CMD) $(PYTEST) -k "memory" -v

test-cache:
	@echo "$(BOLD)$(BLUE)Running cache tests...$(RESET)"
	$(RUN_CMD) $(PYTEST) -k "cache" -v

test-diagnostics:
	@echo "$(BOLD)$(BLUE)Running diagnostics tests...$(RESET)"
	$(RUN_CMD) $(PYTEST) tests/diagnostics/ -v

test-recovery:
	@echo "$(BOLD)$(BLUE)Running recovery tests...$(RESET)"
	$(RUN_CMD) $(PYTEST) -k "recovery" -v

test-validation:
	@echo "$(BOLD)$(BLUE)Running validation tests...$(RESET)"
	$(RUN_CMD) $(PYTEST) -k "validat" -v

# ===================
# Code quality targets
# ===================
format:
	@echo "$(BOLD)$(BLUE)Formatting code with ruff...$(RESET)"
	$(RUN_CMD) ruff format $(PACKAGE_NAME) tests
	$(RUN_CMD) ruff check --fix $(PACKAGE_NAME) tests
	@echo "$(BOLD)$(GREEN)✓ Code formatted!$(RESET)"

lint:
	@echo "$(BOLD)$(BLUE)Running linting checks...$(RESET)"
	$(RUN_CMD) ruff check $(PACKAGE_NAME) tests
	@echo "$(BOLD)$(GREEN)✓ No linting errors!$(RESET)"

type-check:
	@echo "$(BOLD)$(BLUE)Running type checks...$(RESET)"
	$(RUN_CMD) mypy $(PACKAGE_NAME)
	@echo "$(BOLD)$(GREEN)✓ Type checking passed!$(RESET)"

check: lint type-check
	@echo "$(BOLD)$(GREEN)✓ All checks passed!$(RESET)"

quick: format test-fast
	@echo "$(BOLD)$(GREEN)✓ Quick iteration complete!$(RESET)"

security-check:
	@echo "$(BOLD)$(BLUE)Running security analysis...$(RESET)"
	$(RUN_CMD) bandit -r $(PACKAGE_NAME)/ -ll --skip B101,B601,B602,B607
	@echo "$(BOLD)$(GREEN)✓ Security check passed!$(RESET)"

pre-commit-all:
	@echo "$(BOLD)$(BLUE)Running all pre-commit hooks...$(RESET)"
	$(RUN_CMD) pre-commit run --all-files

# ===================
# Documentation targets
# ===================
docs:
	@echo "$(BOLD)$(BLUE)Building documentation...$(RESET)"
	cd $(DOCS_DIR) && $(MAKE) clean html
	@echo "$(BOLD)$(GREEN)✓ Documentation built!$(RESET)"
	@echo "Open: $(DOCS_DIR)/_build/html/index.html"

# ===================
# Build and publish targets
# ===================
build: clean-build
	@echo "$(BOLD)$(BLUE)Building distribution packages...$(RESET)"
	$(RUN_CMD) $(PYTHON) -m build
	@echo "$(BOLD)$(GREEN)✓ Build complete!$(RESET)"
	@echo "Distributions in dist/"

validate:
	@echo "$(BOLD)$(BLUE)Validating package build...$(RESET)"
	$(RUN_CMD) $(PYTHON) -m twine check dist/*
	@echo "$(BOLD)$(GREEN)✓ Package validation passed!$(RESET)"

publish: build validate
	@echo "$(BOLD)$(YELLOW)This will publish $(PACKAGE_NAME) to PyPI!$(RESET)"
	@read -p "Are you sure? [y/N] " -n 1 -r; \
	echo; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		echo "$(BOLD)$(BLUE)Publishing to PyPI...$(RESET)"; \
		$(RUN_CMD) $(PYTHON) -m twine upload dist/* && \
		echo "$(BOLD)$(GREEN)✓ Published to PyPI!$(RESET)"; \
	else \
		echo "Cancelled."; \
	fi

publish-test:
	@echo "$(BOLD)$(BLUE)Publishing to TestPyPI...$(RESET)"
	$(RUN_CMD) $(PYTHON) -m twine upload --repository testpypi dist/*

# ===================
# Benchmark targets
# ===================
benchmark:
	@echo "$(BOLD)$(BLUE)Running performance benchmarks...$(RESET)"
	$(RUN_CMD) $(PYTHON) benchmarks/run_benchmarks.py

benchmark-large:
	@echo "$(BOLD)$(BLUE)Running large dataset benchmarks...$(RESET)"
	$(RUN_CMD) $(PYTHON) benchmarks/run_benchmarks.py --sizes 100000 1000000

# ===================
# Cleanup targets
# ===================
# .git: branch names such as build/x are directories there
CLEAN_PROTECTED_PATHS := -not -path "*/.git/*" \
    -not -path "./.venv/*" \
    -not -path "./venv/*" \
    -not -path "./.claude/*" \
    -not -path "./.specify/*" \
    -not -path "./agent-os/*"

clean-build:
	@echo "$(BOLD)$(BLUE)Removing build artifacts...$(RESET)"
	find . -type d -name "build" \
		$(CLEAN_PROTECTED_PATHS) \
		-prune -exec rm -rf {} +
	find . -type d -name "_build" \
		$(CLEAN_PROTECTED_PATHS) \
		-prune -exec rm -rf {} +
	find . -type d -name "dist" \
		$(CLEAN_PROTECTED_PATHS) \
		-prune -exec rm -rf {} +
	find . -type d -name ".benchmarks" \
		$(CLEAN_PROTECTED_PATHS) \
		-prune -exec rm -rf {} +
	find . -type d -name "nlsq_checkpoints" \
		$(CLEAN_PROTECTED_PATHS) \
		-prune -exec rm -rf {} +
	find . -type d -name "*.egg-info" \
		$(CLEAN_PROTECTED_PATHS) \
		-prune -exec rm -rf {} +
	find . -type d -name "test_checkpoints_fast_mode" \
		$(CLEAN_PROTECTED_PATHS) \
		-prune -exec rm -rf {} +

clean-examples:
	@echo "$(BOLD)$(BLUE)Removing generated example outputs...$(RESET)"
	rm -rf examples/outputs

clean-pyc:
	@echo "$(BOLD)$(BLUE)Removing Python file artifacts...$(RESET)"
	find . -type d -name __pycache__ \
		$(CLEAN_PROTECTED_PATHS) \
		-prune -exec rm -rf {} +
	find . -type f \( -name "*.pyc" -o -name "*.pyo" -o -name "*~" \) \
		$(CLEAN_PROTECTED_PATHS) \
		-delete

clean-test:
	@echo "$(BOLD)$(BLUE)Removing test and coverage artifacts...$(RESET)"
	find . -type d \( -name .pytest_cache -o -name .nlsq_cache -o -name .ruff_cache \
		-o -name .mypy_cache -o -name htmlcov -o -name .hypothesis -o -name .coverage \) \
		$(CLEAN_PROTECTED_PATHS) \
		-prune -exec rm -rf {} +
	find . -type d -name figures \
		$(CLEAN_PROTECTED_PATHS) \
		-prune -exec rm -rf {} +
	find . -type d \( -name checkpoints -o -name checkpoints_example -o -name checkpoints_diagnostics \
		-o -name benchmark_results \) \
		$(CLEAN_PROTECTED_PATHS) \
		-prune -exec rm -rf {} +
	rm -rf coverage.xml coverage.json
	find . -type f \( -name "nlsq_debug_*.log" -o -name "build*.log" -o -name "optimization.log" \) \
		$(CLEAN_PROTECTED_PATHS) \
		-delete

clean: clean-build clean-pyc clean-test
	@echo "$(BOLD)$(GREEN)✓ Cleaned!$(RESET)"
	@echo "$(BOLD)Protected directories preserved:$(RESET) .venv/, venv/, .claude/, .specify/, agent-os/"

clean-all: clean
	@echo "$(BOLD)$(BLUE)Performing deep clean of additional caches...$(RESET)"
	rm -rf .tox/ .nox/ .eggs/ .cache/
	@echo "$(BOLD)$(GREEN)✓ Deep clean complete!$(RESET)"
	@echo "$(BOLD)Protected directories preserved:$(RESET) .venv/, venv/, .claude/, .specify/, agent-os/"

clean-venv:
	@echo "$(BOLD)$(YELLOW)WARNING: This will remove the virtual environment!$(RESET)"
	@echo "$(BOLD)You will need to recreate it manually.$(RESET)"
	@read -p "Are you sure? [y/N] " -n 1 -r; \
	echo; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		echo "$(BOLD)$(BLUE)Removing virtual environment...$(RESET)"; \
		rm -rf $(VENV) venv && \
		echo "$(BOLD)$(GREEN)✓ Virtual environment removed!$(RESET)"; \
	else \
		echo "Cancelled."; \
	fi

# ===================
# Utility targets
# ===================
info:
	@echo "$(BOLD)$(BLUE)Project Information$(RESET)"
	@echo "===================="
	@echo "Project: $(PACKAGE_NAME)"
	@echo "Python: $(shell $(PYTHON) --version 2>&1)"
	@echo "Platform: $(PLATFORM)"
	@echo "Package manager: $(PKG_MANAGER)"
	@echo ""
	@echo "$(BOLD)$(BLUE)Directory Structure$(RESET)"
	@echo "===================="
	@echo "Source: $(SRC_DIR)/"
	@echo "Tests: $(TEST_DIR)/"
	@echo "Docs: $(DOCS_DIR)/"
	@echo ""
	@echo "$(BOLD)$(BLUE)JAX Configuration$(RESET)"
	@echo "=================="
	@$(RUN_CMD) $(PYTHON) -c "import jax; print('JAX version:', jax.__version__); print('Default backend:', jax.default_backend())" || { echo "JAX check failed (see the error above)" >&2; exit 1; }

version:
	@$(RUN_CMD) $(PYTHON) -c "import $(PACKAGE_NAME); print($(PACKAGE_NAME).__version__)" || { \
		echo "$(BOLD)$(RED)Error: could not read the version (see above). If not installed, run 'make install'.$(RESET)" >&2; \
		exit 1; \
	}

validate-install:
	@echo "$(BOLD)$(BLUE)Validating installation...$(RESET)"
	@$(RUN_CMD) $(PYTHON) -c "import $(PACKAGE_NAME); print(f'NLSQ version: {$(PACKAGE_NAME).__version__}'); print('Available modules:', [m for m in dir($(PACKAGE_NAME)) if not m.startswith('_')])"
	@echo "$(BOLD)$(GREEN)✓ Installation validated!$(RESET)"

debug-modules:
	@echo "$(BOLD)$(BLUE)Debugging modules...$(RESET)"
	NLSQ_DEBUG=1 $(RUN_CMD) $(PYTHON) -c "import $(PACKAGE_NAME).stability.recovery, $(PACKAGE_NAME).caching.memory_manager, $(PACKAGE_NAME).caching.unified_cache; print('All modules imported successfully')"

# ===================
# Pre-push verification (run before pushing to ensure CI will pass)
# ===================
verify:
	@echo "$(BOLD)$(BLUE)======================================$(RESET)"
	@echo "$(BOLD)$(BLUE)  FULL LOCAL CI VERIFICATION$(RESET)"
	@echo "$(BOLD)$(BLUE)======================================$(RESET)"
	@echo ""
	@echo "$(BOLD)Step 1/4: Pre-commit hooks$(RESET)"
	@$(RUN_CMD) pre-commit run --all-files || (echo "$(RED)Pre-commit failed!$(RESET)" && exit 1)
	@echo ""
	@echo "$(BOLD)Step 2/4: Type checking$(RESET)"
	@$(RUN_CMD) mypy $(PACKAGE_NAME) || (echo "$(RED)Type check failed!$(RESET)" && exit 1)
	@echo ""
	@echo "$(BOLD)Step 3/4: Security scan$(RESET)"
	@$(RUN_CMD) bandit -r $(PACKAGE_NAME)/ -ll --skip B101,B601,B602,B607 || (echo "$(RED)Security scan failed!$(RESET)" && exit 1)
	@echo ""
	@echo "$(BOLD)Step 4/4: Full test suite$(RESET)"
	@$(RUN_CMD) $(PYTEST) -m "not slow" || (echo "$(RED)Tests failed!$(RESET)" && exit 1)
	@echo ""
	@echo "$(BOLD)$(GREEN)======================================$(RESET)"
	@echo "$(BOLD)$(GREEN)  ALL CHECKS PASSED - SAFE TO PUSH$(RESET)"
	@echo "$(BOLD)$(GREEN)======================================$(RESET)"

verify-fast:
	@echo "$(BOLD)$(BLUE)======================================$(RESET)"
	@echo "$(BOLD)$(BLUE)  QUICK LOCAL CI VERIFICATION$(RESET)"
	@echo "$(BOLD)$(BLUE)======================================$(RESET)"
	@echo ""
	@echo "$(BOLD)Step 1/3: Pre-commit hooks$(RESET)"
	@$(RUN_CMD) pre-commit run --all-files || (echo "$(RED)Pre-commit failed!$(RESET)" && exit 1)
	@echo ""
	@echo "$(BOLD)Step 2/3: Type checking$(RESET)"
	@$(RUN_CMD) mypy $(PACKAGE_NAME) || (echo "$(RED)Type check failed!$(RESET)" && exit 1)
	@echo ""
	@echo "$(BOLD)Step 3/3: Fast tests$(RESET)"
	@$(RUN_CMD) $(PYTEST) -m "not slow" -q || (echo "$(RED)Tests failed!$(RESET)" && exit 1)
	@echo ""
	@echo "$(BOLD)$(GREEN)======================================$(RESET)"
	@echo "$(BOLD)$(GREEN)  QUICK CHECKS PASSED$(RESET)"
	@echo "$(BOLD)$(GREEN)======================================$(RESET)"

install-hooks:
	@echo "$(BOLD)$(BLUE)Installing git hooks...$(RESET)"
	@$(RUN_CMD) pre-commit install
	@rm -f .git/hooks/pre-push  # No pre-push hook - lint runs on commit, CI runs on push
	@echo "$(BOLD)$(GREEN)✓ Git hooks installed!$(RESET)"
	@echo ""
	@echo "$(BOLD)Hooks installed:$(RESET)"
	@echo "  - pre-commit: lint, format, type checks"
	@echo ""
	@echo "$(BOLD)Usage:$(RESET)"
	@echo "  git commit -m 'msg'  → runs pre-commit hooks"
	@echo "  git push             → triggers GitHub Actions CI"
	@echo "  make verify-fast     → full local verification (optional)"

# ===================
# Conda packaging
# ===================
CONDA_BUILD := $(HOME)/miniforge3/bin/conda-build
ANACONDA := $(HOME)/miniforge3/bin/anaconda
CONDA_RECIPE := conda-recipe

conda-install-tools:  ## Install conda-build and anaconda-client into the base env
	@echo "$(BOLD)$(BLUE)Installing conda-build and anaconda-client...$(RESET)"
	conda install -n base -y conda-build anaconda-client
	@echo "$(BOLD)$(GREEN)✓ conda-build and anaconda-client installed!$(RESET)"

conda-build: ## Build the conda package from conda-recipe/meta.yaml
	@echo "$(BOLD)$(BLUE)Building conda package...$(RESET)"
	$(CONDA_BUILD) $(CONDA_RECIPE) --output-folder conda-bld/
	@echo "$(BOLD)$(GREEN)✓ Conda package built in conda-bld/$(RESET)"

conda-upload: ## Upload the built conda package to anaconda.org/imewei
	@echo "$(BOLD)$(BLUE)Uploading conda package to anaconda.org/imewei...$(RESET)"
	OUT=$$($(CONDA_BUILD) $(CONDA_RECIPE) --output-folder conda-bld/ --output) || exit 1; \
	PKG=$$(echo "$$OUT" | tail -1); \
	if [ -z "$$PKG" ]; then echo "$(RED)Error: conda-build reported no package path$(RESET)"; exit 1; fi; \
	$(ANACONDA) upload --user imewei "$$PKG"
	@echo "$(BOLD)$(GREEN)✓ Package uploaded to https://anaconda.org/imewei/nlsq$(RESET)"
