import os
import sys

# リポジトリルートを path に追加（パッケージ qudas を import するため）
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "examples"))

VERSION_FILE_PATH = os.path.join(_REPO_ROOT, "VERSION")

try:
    with open(VERSION_FILE_PATH, encoding="utf-8") as version_file:
        __version__ = version_file.read().strip()
except FileNotFoundError:
    __version__ = "0.0.0+unknown"

project = "Qudas"
copyright = "2024 - 2026, DEVEL Co., Ltd."
author = "KeiichiroHiga"
release = __version__

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',  # ソースコード読み込み用
    'sphinx.ext.viewcode',  # ハイライト済みのソースコードへのリンクを追加
    'sphinx.ext.todo',  # ToDoアイテムのサポート
    'sphinx.ext.napoleon',  # googleスタイルやNumpyスタイルでdocstringを記述した際に必要
    'sphinx.ext.githubpages',
]

# Dataclass fields are already documented via autodoc :members:, so render
# Napoleon Attributes sections as :ivar: fields to avoid duplicate py:attribute entries.
napoleon_use_ivar = True

autodoc_mock_imports = [
    'pennylane',
    'pennylane_lightning',
    'qiskit',
    'qiskit_aer',
    'amplify',
    'dimod',
    'neal',
    'pyqubo',
    'pulp',
]

templates_path = ['_templates']
# 旧 api/ 袋と旧入口ページは再編済みのためビルド対象外（内容は guides / 各層へ移動）
exclude_patterns = [
    "api",
    "api/*",
    "quickstart.rst",
    "user_guide.rst",
]

language = 'en'

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'furo'
html_sidebars = {
    '**': [
        'sidebar/brand.html',
        'sidebar/search.html',
        'sidebar/scroll-start.html',
        'sidebar/navigation.html',
        'sidebar/ethical-ads.html',
        'sidebar/scroll-end.html',
        'sidebar/variant-selector.html',
    ],
}
html_static_path = ['_static']

# コードテーマ
# pygments_style = 'autumn'
# pygments_dark_style = 'autumn'
