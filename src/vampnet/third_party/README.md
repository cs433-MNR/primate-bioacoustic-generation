# Vendored third-party code

| Folder | Source | Licence | Commit |
|---|---|---|---|
| `vampnet_core/` | https://github.com/hugofloresgarcia/vampnet (`vampnet/modules/*`, helpers from `util.py`/`mask.py`) | MIT, (c) 2023 Hugo Flores García & Prem Seetharaman (`LICENSE-vampnet`) | `72e2675` |
| `lac/` | https://github.com/hugofloresgarcia/lac (`lac/model/{lac,base}.py`, `lac/nn/{layers,quantize}.py`) | MIT, (c) 2023 Descript (`LICENSE-lac`) | main, Dec 2026 |

Why vendored: the upstream `vampnet` package pins `torch==2.4.1`, `numpy==1.23` (no Python 3.12
wheels) and pulls `wavebeat`/`gradio`, which cannot be installed next to this project. Only
import paths were changed. Runtime deps: `descript-audiotools`, `einops`, `loralib`.
