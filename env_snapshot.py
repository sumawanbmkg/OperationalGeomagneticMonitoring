import platform, json, torch, psutil
info = {}
info['python_version'] = platform.python_version()
info['pytorch_version'] = torch.__version__
info['cuda_version'] = torch.version.cuda
info['gpu'] = []
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        prop = torch.cuda.get_device_properties(i)
        info['gpu'].append({'model': prop.name, 'memory_mb': prop.total_memory // (1024 * 1024)})
info['cpu_model'] = platform.processor()
info['cpu_cores'] = psutil.cpu_count(logical=False)
info['cpu_threads'] = psutil.cpu_count(logical=True)
info['ram_gb'] = round(psutil.virtual_memory().total / (1024 ** 3), 2)
info['os_version'] = platform.platform()
print(json.dumps(info, indent=2))
