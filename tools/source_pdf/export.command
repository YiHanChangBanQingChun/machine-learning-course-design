#!/bin/zsh
# Finder 双击或从任意目录运行。只使用导出专用的虚拟环境。
set -eu
cd "${0:A:h}/../.."
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
python=.venv-pdf/bin/python
if [[ ! -x $python ]]; then
    python3 -m venv .venv-pdf
fi
if ! "$python" -c 'import reportlab, pygments, pypdf' 2>/dev/null; then
    "$python" -m pip install -r tools/source_pdf/requirements.txt
fi
exec "$python" tools/source_pdf/build.py
