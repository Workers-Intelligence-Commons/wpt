import os
from types import SimpleNamespace

from wpt_utils import build_tools


def tools(tmp_path):
    """A Visual Studio installation with its build tools under tmp_path: vswhere, vcvars64.bat, and the folder
    of cl, which vcvars64.bat puts on the search path. Gives (environ, run, the folder of cl, vcvars64.bat, the
    commands run)."""
    vswhere = build_tools.vswhere({"ProgramFiles(x86)": str(tmp_path / "x86")})
    vswhere.parent.mkdir(parents=True)
    vswhere.write_bytes(b"")
    installation = tmp_path / "Build Tools"
    script = installation / build_tools.VCVARS
    script.parent.mkdir(parents=True)
    script.write_text("")
    compiler = tmp_path / "MSVC" / "bin"
    compiler.mkdir(parents=True)
    (compiler / "cl").write_text("")
    (compiler / "cl").chmod(0o755)
    environ = {"ProgramFiles(x86)": str(tmp_path / "x86"), "PATH": str(tmp_path / "elsewhere"), "KEEP": "1",
               "ComSpec": r"C:\Windows\system32\cmd.exe"}
    commands = []

    def run(command, capture_output):
        commands.append(command)
        if isinstance(command, list):  # vswhere
            return SimpleNamespace(returncode=0, stdout=f"{installation}\r\n".encode())
        shown = f"=C:=C:\\work\r\nKEEP=1\r\nPATH={compiler}{os.pathsep}{tmp_path / 'elsewhere'}\r\nINCLUDE=C:\\vc\\include\r\n"
        return SimpleNamespace(returncode=0, stdout=shown.encode("utf-16-le"))

    return environ, run, compiler, script, commands


def test_the_build_tools_environment_is_loaded_when_cl_is_not_on_the_search_path(tmp_path):
    environ, run, compiler, script, commands = tools(tmp_path)
    assert build_tools.load(environ, run, windows=True) == script
    assert environ["PATH"].split(os.pathsep)[0] == str(compiler) and environ["INCLUDE"] == r"C:\vc\include"
    assert environ["KEEP"] == "1" and "=C:" not in environ and "" not in environ
    assert commands[0][1:] == ["-latest", "-products", "*", "-requires", build_tools.REQUIRES, "-property",
                               "installationPath", "-utf8"]
    assert f'""{script}" >nul 2>&1 && set"' in commands[1] and " /u " in commands[1]
    # cl found now: nothing more is run or loaded
    assert build_tools.load(environ, run, windows=True) is None and len(commands) == 2


def test_nothing_is_loaded_on_another_system_without_build_tools_or_when_vcvars_leaves_no_cl(tmp_path):
    environ, run, compiler, script, commands = tools(tmp_path)
    before = dict(environ)
    assert build_tools.load(environ, run, windows=False) is None and not commands
    script.unlink()
    assert build_tools.load(environ, run, windows=True) is None and environ == before
    script.write_text("")
    (compiler / "cl").unlink()
    assert build_tools.load(environ, run, windows=True) is None and environ == before
    failing = lambda command, capture_output: SimpleNamespace(returncode=1, stdout=b"")
    assert build_tools.load(environ, failing, windows=True) is None and environ == before
