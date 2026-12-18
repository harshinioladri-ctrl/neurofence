@echo off
python -m neurofence demo --output-dir artifacts
python -m neurofence validate
pause
