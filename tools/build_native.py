from pathlib import Path
import shutil
import subprocess

root=Path(__file__).resolve().parents[1]
source=root/'bs2/native/eval.c'
obj=source.with_suffix('.obj')
dll=source.parent/'bs2_eval.dll'
clang=shutil.which('clang')
linker=shutil.which('lld-link')
if not clang or not linker:
    raise RuntimeError('Native Windows build requires clang and lld-link')
subprocess.run([clang,'--target=x86_64-pc-windows-msvc','-c',str(source),'-O3',
                '-ffreestanding','-fno-builtin','-fno-stack-protector','-ffp-contract=off',
                '-o',str(obj)],check=True)
subprocess.run([linker,'/DLL','/NOENTRY','/NODEFAULTLIB',f'/OUT:{dll}',str(obj)],check=True)
print(dll)
