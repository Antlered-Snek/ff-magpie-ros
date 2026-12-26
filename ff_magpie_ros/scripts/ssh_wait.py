import os
import socket
import sys
import tempfile
import time

host = sys.argv[1]
password = sys.argv[2]
ssh_args = sys.argv[3:]
print(f'Waiting for SSH service at {host}:22...', flush=True)
while True:
    try:
        with socket.create_connection((host, 22), timeout=1):
            break
    except OSError:
        time.sleep(1)
print(f'SSH service at {host}:22 is reachable; connecting.', flush=True)

askpass = tempfile.NamedTemporaryFile(
    mode='w',
    prefix='ff_magpie_ssh_askpass_',
    delete=False,
)
askpass.write('#!/usr/bin/env python3\n')
askpass.write('import os\n')
askpass.write("print(os.environ['FF_MAGPIE_SSH_PASSWORD'])\n")
askpass.close()
os.chmod(askpass.name, 0o700)

environment = os.environ.copy()
environment['SSH_ASKPASS'] = askpass.name
environment['SSH_ASKPASS_REQUIRE'] = 'force'
environment['FF_MAGPIE_SSH_PASSWORD'] = password
os.execvpe('ssh', ['ssh', *ssh_args], environment)