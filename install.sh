#!/bin/bash
# Veystrix installer for Apple Silicon Macs (arm64) and Linux NVIDIA CUDA GPUs (x86_64).
#   curl -fsSL https://raw.githubusercontent.com/Veystrix/Veystrix-Engine/main/install.sh | bash
# Installs the newest Veystrix terminal build into ~/.veystrix/
# and a `veystrix` command into ~/.local/bin (override with VEYSTRIX_BIN_DIR).
# On Linux x86_64 with an NVIDIA GPU, downloads a prebuilt CUDA bundle if published,
# or builds the native CUDA C++ engine from source automatically (auto-detecting GPU sm_XX).
set -euo pipefail
REPO="Veystrix/Veystrix-Engine"
PUBKEY="RWRqvDsIRe4F5ZmA+iMcMf+cnRjiG+k6NDEQFm7m0BsyVNmP/p9IUceg"
HOME_DIR="$HOME/.veystrix"
BIN_DIR="${VEYSTRIX_BIN_DIR:-$HOME/.local/bin}"
die() { echo "veystrix install: $*" >&2; exit 1; }

OS="$(uname -s)"
ARCH="$(uname -m)"
if [[ "$OS" == "Darwin" && "$ARCH" == "arm64" ]]; then
  TARGET_SUFFIX="arm64"
  SHA_CMD="shasum -a 256"
  SHELL_RC="~/.zshrc"
elif [[ "$OS" == "Linux" && "$ARCH" == "x86_64" ]]; then
  TARGET_SUFFIX="linux-x86_64-cuda"
  SHA_CMD="sha256sum"
  SHELL_RC="~/.bashrc"
else
  die "Veystrix supports Apple silicon macOS (arm64) and Linux x86_64 CUDA"
fi

install_linux_cuda_from_source() {
  echo "==> building Veystrix CUDA engine from source for Linux x86_64"
  command -v git >/dev/null 2>&1 || die "git is required (sudo apt-get install -y git)"
  command -v cmake >/dev/null 2>&1 || die "cmake is required (sudo apt-get install -y cmake build-essential liblz4-dev)"
  command -v nvcc >/dev/null 2>&1 || die "CUDA toolkit (nvcc) is required. Install CUDA 12+ and ensure nvcc is on PATH."

  local py_cmd=""
  for cand in python3.13 python3.12 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null; then
        py_cmd="$cand"
        break
      fi
    fi
  done
  [[ -n "$py_cmd" ]] || die "Python >= 3.12 is required (found none on PATH)"

  # Auto-detect NVIDIA GPU compute capabilities (e.g. 7.5 -> 75, 8.9 -> 89, 12.0 -> 120)
  local cuda_archs="${VEYSTRIX_CUDA_ARCHS:-}"
  if [[ -z "$cuda_archs" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    cuda_archs="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
      | tr -d ' .' | sort -u | paste -sd ';' - || true)"
  fi
  if [[ -z "$cuda_archs" ]]; then
    cuda_archs="75;80;86;89;90"
  fi
  echo "==> detected CUDA architectures: $cuda_archs"

  local src_dir="$HOME_DIR/src"
  local build_dir="$HOME_DIR/build-cuda"
  local venv_dir="$HOME_DIR/venv"
  local ref="${VEYSTRIX_REF:-v0.2.0}"
  mkdir -p "$HOME_DIR"

  if [[ ! -d "$src_dir/.git" ]]; then
    git clone "https://github.com/$REPO.git" "$src_dir"
  fi
  git -C "$src_dir" fetch --tags origin
  if git -C "$src_dir" rev-parse --verify "refs/tags/$ref" >/dev/null 2>&1; then
    git -C "$src_dir" checkout -q "refs/tags/$ref"
  elif git -C "$src_dir" rev-parse --verify "origin/$ref" >/dev/null 2>&1; then
    git -C "$src_dir" checkout -q -B "$ref" "origin/$ref"
  else
    git -C "$src_dir" checkout -q origin/main
  fi

  echo "==> compiling C++/CUDA engine ($cuda_archs)..."
  cmake -S "$src_dir/cpp/engine" -B "$build_dir" \
    -DVEYSTRIX_BACKEND=cuda \
    -DCMAKE_CUDA_ARCHITECTURES="$cuda_archs" \
    -DCMAKE_BUILD_TYPE=Release
  cmake --build "$build_dir" -j"$(nproc)"
  [[ -f "$build_dir/libveystrix_c.so" ]] || die "CUDA build succeeded but libveystrix_c.so was not found"

  echo "==> installing Python CLI & OpenAI/Anthropic server runtime..."
  if command -v uv >/dev/null 2>&1; then
    uv venv --python "$py_cmd" "$venv_dir"
    uv pip install --python "$venv_dir/bin/python" -e "$src_dir[cuda]"
  else
    "$py_cmd" -m venv "$venv_dir"
    "$venv_dir/bin/pip" install --upgrade pip
    "$venv_dir/bin/pip" install -e "$src_dir[cuda]"
  fi

  mkdir -p "$BIN_DIR"
  cat > "$BIN_DIR/veystrix" <<'SH'
#!/bin/sh
export VEYSTRIX_ENGINE="${VEYSTRIX_ENGINE:-cpp}"
export VEYSTRIX_CPP_LIB="${VEYSTRIX_CPP_LIB:-$HOME/.veystrix/build-cuda/libveystrix_c.so}"
export VEYSTRIX_SOURCE_CPP="${VEYSTRIX_SOURCE_CPP:-1}"
exec "$HOME/.veystrix/venv/bin/veystrix" "$@"
SH
  chmod 755 "$BIN_DIR/veystrix"

  echo "==> installed Veystrix CUDA (0.2.0) into $HOME_DIR"
  echo "    quick start:"
  echo "      veystrix models pull inkling2-mini"
  echo "      veystrix start                  # OpenAI http://127.0.0.1:8080/v1 + Anthropic API"
  echo "      veystrix run opencode           # or: veystrix connect opencode"
  case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) echo "    add $BIN_DIR to your PATH, e.g.:  echo 'export PATH=\"$BIN_DIR:\$PATH\"' >> $SHELL_RC" ;;
  esac
  exit 0
}

if [[ "$OS" == "Linux" && "${VEYSTRIX_FROM_SOURCE:-0}" == "1" ]]; then
  install_linux_cuda_from_source
fi

echo "==> finding the newest Veystrix build ($TARGET_SUFFIX)"
api="$(curl -fsSL -H 'Accept: application/vnd.github+json' "https://api.github.com/repos/$REPO/releases?per_page=30" || true)"
url="$(printf '%s' "$api" | grep -o "\"browser_download_url\": *\"[^\"]*/veystrix-engine-[^\"]*-${TARGET_SUFFIX}\\.tar\\.gz\"" \
       | head -1 | sed 's/.*"\(https:[^"]*\)"$/\1/' || true)"

if [[ -z "$url" ]]; then
  if [[ "$OS" == "Linux" && "$ARCH" == "x86_64" ]]; then
    echo "    (no prebuilt $TARGET_SUFFIX tarball published yet; falling back to native CUDA source build)"
    install_linux_cuda_from_source
  fi
  die "no Veystrix terminal build for $TARGET_SUFFIX is published yet"
fi

base="${url%/*}"; asset="${url##*/}"; version="${asset#veystrix-engine-}"; version="${version%-${TARGET_SUFFIX}.tar.gz}"

WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
echo "==> downloading Veystrix $version"
curl -fL --progress-bar -o "$WORK/$asset" "$url"
curl -fsSL -o "$WORK/SHA256SUMS.txt" "$base/SHA256SUMS.txt"
curl -fsSL -o "$WORK/SHA256SUMS.txt.minisig" "$base/SHA256SUMS.txt.minisig"

if command -v minisign >/dev/null 2>&1; then
  minisign -Vm "$WORK/SHA256SUMS.txt" -P "$PUBKEY" >/dev/null || die "signature check FAILED; nothing was installed"
  echo "==> signature OK"
else
  echo "    (minisign not installed: checking the SHA-256 only; \`veystrix update\` checks signatures)"
fi
want="$(awk -v n="$asset" '$2==n {print $1}' "$WORK/SHA256SUMS.txt")"
have="$($SHA_CMD "$WORK/$asset" | awk '{print $1}')"
[[ -n "$want" && "$want" == "$have" ]] || die "checksum mismatch for $asset; nothing was installed"
echo "==> checksum OK"

mkdir -p "$HOME_DIR"
stage="$(mktemp -d "$HOME_DIR/engine.new-XXXXXX")"
tar -xzf "$WORK/$asset" -C "$stage"
[[ -x "$stage/engine/bin/veystrix" ]] || { rm -rf "$stage"; die "the download is not a Veystrix bundle"; }
rm -rf "$HOME_DIR/engine.previous"
[[ -d "$HOME_DIR/engine" ]] && mv "$HOME_DIR/engine" "$HOME_DIR/engine.previous"
mv "$stage/engine" "$HOME_DIR/engine" && rmdir "$stage"
rm -rf "$HOME_DIR/engine.previous"

mkdir -p "$BIN_DIR"
cat > "$BIN_DIR/veystrix" <<'SH'
#!/bin/sh
exec "$HOME/.veystrix/engine/bin/veystrix" "$@"
SH
chmod 755 "$BIN_DIR/veystrix"

echo "==> installed Veystrix $version"
case ":$PATH:" in
  *":$BIN_DIR:"*) echo "    run: veystrix" ;;
  *) echo "    add $BIN_DIR to your PATH, e.g.:  echo 'export PATH=\"$BIN_DIR:\$PATH\"' >> $SHELL_RC"
     echo "    then run: veystrix" ;;
esac
