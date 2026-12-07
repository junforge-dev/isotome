"""Cancellable process-tree execution, with bounded diagnostics and structured events."""
import contextlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time


_DLL_LOCK = threading.Lock()


@contextlib.contextmanager
def external_dll_directory():
    if os.name != 'nt' or not getattr(sys, 'frozen', False):
        yield
        return
    import ctypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.SetDllDirectoryW.argtypes = [ctypes.c_wchar_p]
    kernel.GetDllDirectoryW.argtypes = [ctypes.c_uint32, ctypes.c_wchar_p]
    with _DLL_LOCK:
        previous = ctypes.create_unicode_buffer(32768)
        kernel.GetDllDirectoryW(len(previous), previous)
        kernel.SetDllDirectoryW(None)
        try:
            yield
        finally:
            kernel.SetDllDirectoryW(previous.value or None)


def external_environment():
    """Keep external Python and native libraries independent of the desktop bundle."""
    env = os.environ.copy()
    for key in ('PYTHONHOME', 'PYTHONPATH', '__PYVENV_LAUNCHER__', 'QT_PLUGIN_PATH',
                'QT_QPA_PLATFORM_PLUGIN_PATH', 'QML2_IMPORT_PATH', 'QML_IMPORT_PATH'):
        env.pop(key, None)
    bundle = getattr(sys, '_MEIPASS', None)
    if bundle:
        for key in list(env):
            if key.startswith(('_PYI_', 'DYLD_', 'PYINSTALLER_')) or key == '_MEIPASS2':
                env.pop(key)
        env['PATH'] = os.pathsep.join(path for path in env.get('PATH', '').split(os.pathsep)
                                      if path and not Path(path).is_relative_to(bundle))
        original = env.pop('LD_LIBRARY_PATH_ORIG', None)
        env.pop('LD_LIBRARY_PATH', None)
        if original:
            env['LD_LIBRARY_PATH'] = original
    return env


def terminate_tree(process):
    if os.name == 'nt':
        if process.poll() is None:
            subprocess.run(['taskkill.exe','/PID',str(process.pid),'/T','/F'],
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10,
                creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        # Children may outlive an already exited parent.
        try:
            os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_process(command, log_path, cancel, on_event=lambda event: None, *, timeout=None, env=None):
    if cancel.is_set():
        raise InterruptedError()
    options = ({'creationflags':subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW | 4}
               if os.name == 'nt' else {'start_new_session':True})
    environment = external_environment()
    environment.update(env or {})
    environment.update(PYTHONUNBUFFERED='1',PYTHONIOENCODING='utf-8')
    started=time.monotonic()
    with open(log_path,'w',encoding='utf-8') as log:
        job = None
        lifetime_read = lifetime_write = None
        if os.name == 'nt':
            from radforge_ai.windows_inference_job import WindowsInferenceJob
            job = WindowsInferenceJob()
        else:
            helper = Path(__file__).with_name('posix_inference_supervisor.py')
            if not helper.is_file():
                raise FileNotFoundError('Inference process ownership resource is missing')
            lifetime_read, lifetime_write = os.pipe()
            options['pass_fds'] = (lifetime_read,)
            # sys.executable can be the frozen GUI; command[0] is external Python.
            command = [command[0], str(helper), str(lifetime_read), *command]
        try:
            with external_dll_directory():
                process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=environment,**options)
        except BaseException:
            if job:job.close()
            if lifetime_write is not None:os.close(lifetime_write)
            raise
        finally:
            if lifetime_read is not None:os.close(lifetime_read)
        pending=''
        try:
            if job:job.attach_and_resume(process.pid)
            with open(log_path,encoding='utf-8',errors='replace') as reader:
                while True:
                    chunk=reader.read(65536)
                    pending+=chunk
                    lines=pending.split('\n');pending=lines.pop()[-65536:]
                    for line in lines:
                        if line.startswith('VOXPLANE_EVENT '):
                            try: on_event(json.loads(line[14:]))
                            except (ValueError,TypeError): pass
                    if cancel.is_set():
                        raise InterruptedError()
                    if timeout is not None and time.monotonic()-started > timeout:
                        raise TimeoutError('Environment check timed out')
                    code=process.poll()
                    if code is not None:
                        # Drain any final complete lines on the next pass.
                        remainder=reader.read()
                        for line in (pending+remainder).splitlines():
                            if line.startswith('VOXPLANE_EVENT '):
                                try:on_event(json.loads(line[14:]))
                                except (ValueError,TypeError):pass
                        if code:
                            raise RuntimeError(f'Process exited with code {code}')
                        return
                    cancel.wait(.1)
        finally:
            if job:
                job.close()  # Kills descendants even after the bridge has exited.
                if process.poll() is None:process.kill()  # Also covers failed assignment.
                process.wait()
            else:
                # EOF is observed independently of the GUI's lifetime. The
                # supervisor owns signalling/reaping its anchored job group.
                os.close(lifetime_write)
                process.wait(timeout=10)
