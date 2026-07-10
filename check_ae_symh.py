"""Check if AE/SYM-H indices available on server or local."""
import sys
sys.path.insert(0, 'D:/multi/scalogramv3/intial')
from pathlib import Path

# Check local first
BASE = Path('D:/multi/scalogramv3')
for pattern in ['*AE*','*ae_*','*symh*','*SYM*','*omni*','*OMNI*','*ace*']:
    found = list(BASE.rglob(pattern))
    if found:
        print(f'LOCAL {pattern}: {[str(f) for f in found[:3]]}')

# Check server
try:
    from geomagnetic_fetcher import SSH_CONFIG
    import paramiko

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(hostname=SSH_CONFIG['host'], port=SSH_CONFIG['port'],
                username=SSH_CONFIG['username'], password=SSH_CONFIG['password'],
                timeout=20)
    sftp = ssh.open_sftp()

    # Check home directory structure
    dirs_to_check = ['/home/precursor', '/home/precursor/SEISMO',
                     '/home/precursor/DATA', '/var/data']
    for d in dirs_to_check:
        try:
            items = sftp.listdir(d)
            print(f'SERVER {d}: {items[:15]}')
        except Exception as e:
            print(f'SERVER {d}: {e}')

    # Search for AE/SYM files
    cmds = [
        'find /home/precursor -name "*AE*" -type f 2>/dev/null | head -10',
        'find /home/precursor -name "*SYM*" -type f 2>/dev/null | head -10',
        'find /home/precursor -name "*omni*" -type f 2>/dev/null | head -10',
        'ls /home/precursor/',
    ]
    for cmd in cmds:
        _, stdout, _ = ssh.exec_command(cmd)
        r = stdout.read().decode().strip()
        if r:
            print(f'CMD [{cmd[:40]}]: {r[:200]}')
        else:
            print(f'CMD [{cmd[:40]}]: (empty)')

    sftp.close(); ssh.close()
    print('SERVER_ACCESS = SUCCESS')
except Exception as e:
    print(f'Server check error: {e}')
