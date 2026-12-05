#!/usr/bin/env bash
set -euo pipefail
echo "=========================================="
echo "Dev Container セットアップを開始します"
echo "=========================================="

# --- Gitの安全ディレクトリ設定 ---
sudo git config --system --add safe.directory "${containerWorkspaceFolder:-/workspaces/graduation-research}"

# --- LaTeX (日本語対応 TeX Live) のインストール ---
if ! command -v latexmk &> /dev/null; then
  echo "--- TeX Live をインストールします ---"
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends \
    texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended \
    texlive-lang-japanese texlive-luatex texlive-science texlive-bibtex-extra \
    latexmk fonts-ipaexfont lmodern
  sudo rm -rf /var/lib/apt/lists/*
fi

# --- X-13ARIMA-SEATS (x13as) のインストール ---
# statsmodels の季節調整(x13_arima_analysis)が PATH 上の x13as を呼び出すため。
if ! command -v x13as &> /dev/null; then
  echo "--- X-13ARIMA-SEATS をインストールします ---"
  X13_VERSION="v1-1-b62"
  X13_SHA256="a91d37bb2fef46237e1eadd7d9b4f1c00a422d58f6b286c9bfe485289e8ac6f5"
  tmp="$(mktemp -d)"
  curl -sSL -o "${tmp}/x13as.tar.gz" \
    "https://www2.census.gov/software/x-13arima-seats/x13as/unix-linux/program-archives/x13as_ascii-${X13_VERSION}.tar.gz"
  echo "${X13_SHA256}  ${tmp}/x13as.tar.gz" | sha256sum -c -
  tar xzf "${tmp}/x13as.tar.gz" -C "${tmp}"
  sudo install -m 755 "${tmp}/x13as/x13as_ascii" /usr/local/bin/x13as
  rm -rf "${tmp}"
fi

# --- Node.js 依存パッケージのインストール ---
if [ -f "package.json" ]; then
  echo "--- npm install を実行します ---"
  npm install
fi

# --- libpython の共有ライブラリを動的リンカに登録 ---
# devcontainer.json の enableShared により Python は共有ライブラリ版でビルドされるが、
# その配置先がライブラリ検索パスに含まれていなかったため、venv 内の Python を起動できるよう修正した。
PYTHON_LIBDIR="$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
echo "${PYTHON_LIBDIR}" | sudo tee /etc/ld.so.conf.d/python.conf > /dev/null
sudo ldconfig

# --- Python 依存パッケージのインストール（Poetry） ---
if [ -f "pyproject.toml" ]; then
  if ! command -v poetry &> /dev/null; then
    echo "--- Poetry をインストールします ---"
    curl -sSL https://install.python-poetry.org | POETRY_VERSION=2.5.1 python3 -
    export PATH="/home/vscode/.local/bin:$PATH"
  fi
  poetry config virtualenvs.in-project true
  echo "--- poetry install を実行します ---"
  poetry install
fi

# --- Claude Code CLI のインストール ---
if ! command -v claude &> /dev/null; then
  echo "--- Claude Code CLI をインストールします ---"
  npm install -g @anthropic-ai/claude-code@latest
fi

# --- バージョン確認（デバッグ用） ---
echo "--- インストール済みバージョン ---"
echo "Node: $(node -v)"
echo "npm: $(npm -v)"
echo "Python: $(python3 --version)"
echo "Poetry: $(poetry --version 2>/dev/null || echo '未インストール')"
echo "LaTeX: $(latexmk --version 2>/dev/null | head -n 2 | tail -n 1 || echo '未インストール')"
echo "X-13ARIMA-SEATS: $(command -v x13as || echo '未インストール')"
echo "Claude Code: $(claude --version 2>/dev/null || echo '未インストール')"

echo "=========================================="
echo "Dev Container セットアップが完了しました"
echo "=========================================="
