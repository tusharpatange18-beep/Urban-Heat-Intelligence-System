import os
import subprocess
import sys

root = r'c:\Users\tusha\OneDrive\Desktop\GOAL\UHIA_project'
os.chdir(root)
python_exe = r'C:\Users\tusha\AppData\Local\Programs\Python\Python312\python.exe'

for script in ['scripts/37_weather_multi_year.py', 'scripts/38_merge_multi_year_data.py']:
    print(f'RUNNING {script}')
    result = subprocess.run([python_exe, script], cwd=root, capture_output=True, text=True)
    print(result.stdout, end='')
    if result.stderr:
        print(result.stderr, end='')
    print(f'EXIT_CODE {result.returncode}')
    print('=' * 70)
