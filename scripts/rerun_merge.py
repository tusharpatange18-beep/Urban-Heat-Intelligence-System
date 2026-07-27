import os
import subprocess

root = r'C:\Users\tusha\OneDrive\Desktop\GOAL\UHIA_project'
output = os.path.join(root, 'Data', 'processed', 'reports', 'final_environmental_dataset_2023_2025.csv')
print('exists before', os.path.exists(output))
if os.path.exists(output):
    os.remove(output)
print('exists after', os.path.exists(output))
subprocess.run([r'C:\Users\tusha\AppData\Local\Programs\Python\Python312\python.exe', 'scripts/38_merge_multi_year_data.py'], cwd=root, check=False)
