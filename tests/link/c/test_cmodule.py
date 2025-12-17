"""
We don't have real tests for the cache, but it would be great to make them!

But this one tests a current behavior that isn't good: the c_code isn't
deterministic based on the input type and the op.
"""

import multiprocessing
import re
import sys
import sysconfig
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import pytensor
import pytensor.tensor as pt
from pytensor.compile.maker import function
from pytensor.compile.ops import DeepCopyOp
from pytensor.configdefaults import config
from pytensor.graph.basic import Apply
from pytensor.graph.fg import FunctionGraph
from pytensor.link.c.basic import CLinker
from pytensor.link.c.cmodule import (
    GCC_compiler,
    ModuleCache,
    default_blas_ldflags,
    std_include_dirs,
    std_lib_dirs_and_libs,
)
from pytensor.link.c.exceptions import CompileError
from pytensor.link.c.op import COp
from pytensor.tensor.type import dvectors, vector


class MyOp(DeepCopyOp):
    nb_called = 0

    def c_code_cache_version(self):
        return ()

    def c_code(self, node, name, inputs, outputs, sub):
        MyOp.nb_called += 1
        (iname,) = inputs
        (oname,) = outputs
        fail = sub["fail"]
        itype = node.inputs[0].type.__class__
        if itype in self.c_code_and_version:
            code, version = self.c_code_and_version[itype]
            rand = np.random.random()
            return f'printf("{rand}\\n");{code % locals()}'
        # Else, no C code
        return super(DeepCopyOp, self).c_code(node, name, inputs, outputs, sub)


class MyAdd(COp):
    __props__ = ()

    def make_node(self, *inputs):
        outputs = [vector()]
        return Apply(self, inputs, outputs)

    def perform(self, node, inputs, output_storage):
        (out,) = output_storage
        out[0] = inputs[0][0] + 1

    def c_code(self, node, name, inputs, outputs, sub):
        (x,) = inputs
        (z,) = outputs
        return f"{z} = {x} + 1;"


class MyAddVersioned(MyAdd):
    def c_code_cache_version(self):
        return (1,)


def test_compiler_error():
    with pytest.raises(CompileError), tempfile.TemporaryDirectory() as dir_name:
        GCC_compiler.compile_str("module_name", "blah", location=dir_name)


@pytest.mark.parametrize("library", ["python3.15", ":libmissing.so.1"])
def test_compiler_error_names_missing_library(library, capsys, tmp_path):
    stderr = (
        f"/opt/conda/bin/x86_64-conda-linux-gnu-ld: cannot find -l{library}: "
        "No such file or directory\n"
    ).encode()
    with (
        patch(
            "pytensor.link.c.cmodule.output_subprocess_Popen",
            return_value=(b"", stderr, 1),
        ),
        pytest.raises(CompileError),
    ):
        GCC_compiler.compile_str("module_name", "", location=tmp_path)
    reported = re.findall(r"library (.*) is not found\.", capsys.readouterr().out)
    assert reported == [library]


def test_std_include_dirs_uses_python_install_scheme(tmp_path):
    paths = {
        "include": str(tmp_path / "include" / "python"),
        "platinclude": str(tmp_path / "platform" / "include"),
    }
    with patch("pytensor.link.c.cmodule.sysconfig") as scheme:
        scheme.get_path.side_effect = paths.__getitem__
        assert set(paths.values()).issubset(std_include_dirs())


@pytest.mark.parametrize(
    "platform, expected_libs",
    [("linux", []), ("darwin", []), ("win32", ["python314"])],
)
def test_std_lib_dirs_and_libs(platform, expected_libs, tmp_path, monkeypatch):
    import setuptools._distutils.sysconfig as distutils_sysconfig

    python_version = "3.14"
    libdir = str(tmp_path / "lib")
    config_vars = {"LIBDIR": libdir}
    monkeypatch.setattr(distutils_sysconfig, "get_config_var", config_vars.__getitem__)
    monkeypatch.setattr(
        distutils_sysconfig, "get_python_inc", lambda: str(tmp_path / "include")
    )
    monkeypatch.setattr(
        distutils_sysconfig,
        "get_python_lib",
        lambda **kwargs: str(tmp_path / "lib" / f"python{python_version}"),
    )
    monkeypatch.setattr(sysconfig, "get_python_version", lambda: python_version)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(std_lib_dirs_and_libs, "data", None)

    expected_dirs = [libdir]
    if platform == "win32":
        expected_dirs.insert(0, str(tmp_path / "libs"))
    assert std_lib_dirs_and_libs() == (expected_libs, expected_dirs)


def test_inter_process_cache():
    """
    TODO FIXME: This explanation is very poorly written.

    When a `COp` with `COp.c_code`, but no version. If we have two `Apply`
    nodes in a graph with distinct inputs variable, but the input variables
    have the same `Type`, do we reuse the same module? Even if they would
    generate different `COp.c_code`?  Currently this test show that we generate
    the `COp.c_code` only once.

    This is to know if the `COp.c_code` can add information specific to the
    ``node.inputs[*].owner`` like the name of the variable.

    """

    x, y = dvectors("xy")
    f = function([x, y], [MyOp()(x), MyOp()(y)], mode="CVM")
    f(np.arange(60), np.arange(60))
    assert MyOp.nb_called == 1

    # What if we compile a new function with new variables?
    x, y = dvectors("xy")
    f = function([x, y], [MyOp()(x), MyOp()(y)], mode="CVM")
    f(np.arange(60), np.arange(60))
    assert MyOp.nb_called == 1


@pytest.mark.filterwarnings("error")
def test_cache_versioning():
    """Make sure `ModuleCache._add_to_cache` is working."""

    my_add = MyAdd()
    with pytest.warns(match=".*specifies no C code cache version.*"):
        assert my_add.c_code_cache_version() == ()

    my_add_ver = MyAddVersioned()
    assert my_add_ver.c_code_cache_version() == (1,)

    assert len(MyOp.__props__) == 0
    assert len(MyAddVersioned.__props__) == 0

    x = vector("x")

    z = my_add(x)
    z_v = my_add_ver(x)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as dir_name:
        cache = ModuleCache(dir_name)

        lnk = CLinker().accept(FunctionGraph(outputs=[z]))
        with pytest.warns(match=".*specifies no C code cache version.*"):
            key = lnk.cmodule_key()
        assert key[0] == ()

        with pytest.warns(match=".*c_code_cache_version.*"):
            cache.module_from_key(key, lnk)

        lnk_v = CLinker().accept(FunctionGraph(outputs=[z_v]))
        key_v = lnk_v.cmodule_key()
        assert len(key_v[0]) > 0

        assert key_v not in cache.entry_from_key

        stats_before = cache.stats[2]
        cache.module_from_key(key_v, lnk_v)
        assert stats_before < cache.stats[2]


def test_flag_detection():
    """
    TODO FIXME: This is a very poor test.

    Check that the code detecting blas flags does not raise any exception.
    It used to happen on Python 3 because of improper string handling,
    but was not detected because that path is not usually taken,
    so we test it here directly.
    """
    res = GCC_compiler.try_flags(["-lblas"])
    assert isinstance(res, bool)


@pytest.mark.parametrize(
    "version, use_ld64",
    [
        ("Apple clang version 20.0.0", True),
        ("Apple clang version 21.0.0 (clang-2100.3.23.3)", False),
        ("clang version 20.1.0", False),
    ],
)
def test_macos_linker_flags(version, use_ld64):
    with (
        patch("sys.platform", "darwin"),
        config.change_flags(cxx="clang++", gcc__cxxflags=""),
        patch.object(
            config._config_var_dict["gcc_version_str"], "val", version, create=True
        ),
    ):
        flags = GCC_compiler.compile_args(march_flags=False)
    assert ("-ld64" in flags) == use_ld64


@pytest.fixture(
    scope="module",
    params=[
        "mkl_intel",
        "mkl_gnu",
        "accelerate",
        "openblas",
        "lapack",
        "blas",
        "no_blas",
    ],
)
def blas_libs(request):
    key = request.param
    libs = {
        "mkl_intel": ["mkl_core", "mkl_rt", "mkl_intel_thread", "iomp5", "pthread"],
        "mkl_gnu": ["mkl_core", "mkl_rt", "mkl_gnu_thread", "gomp", "pthread"],
        "accelerate": ["vecLib_placeholder"],
        "openblas": ["openblas", "gfortran", "gomp", "m"],
        "lapack": ["lapack", "blas", "cblas", "m"],
        "blas": ["blas", "cblas"],
        "no_blas": [],
    }
    return libs[key]


@pytest.fixture(scope="function", params=["Linux", "Windows", "Darwin"])
def mock_system(request):
    with patch("platform.system", return_value=request.param):
        yield request.param


@pytest.fixture()
def cxx_search_dirs(blas_libs, mock_system):
    libext = {"Linux": "so", "Windows": "dll", "Darwin": "dylib"}
    libraries = []
    enabled_accelerate_framework = False
    with tempfile.TemporaryDirectory() as d:
        flags = None
        for lib in blas_libs:
            if lib == "vecLib_placeholder":
                if mock_system != "Darwin":
                    flags = ""
                else:
                    flags = "-framework Accelerate"
                    enabled_accelerate_framework = True
            else:
                lib_path = Path(d) / f"{lib}.{libext[mock_system]}"
                lib_path.write_bytes(b"1")
                libraries.append(lib_path)
                if flags is None:
                    flags = f"-l{lib}"
                else:
                    flags += f" -l{lib}"
        if "gomp" in blas_libs and "mkl_gnu_thread" not in blas_libs:
            flags += " -fopenmp"
        if len(blas_libs) == 0:
            flags = ""
        yield (
            f"libraries: ={d}".encode(sys.stdout.encoding),
            flags,
            enabled_accelerate_framework,
        )


@pytest.mark.parametrize(
    "working_cxx", [True, False], ids=["Working_CXX", "Broken_CXX"]
)
@patch("pytensor.link.c.cmodule.std_lib_dirs", return_value=[])
@patch("pytensor.link.c.cmodule.check_mkl_openmp", return_value=None)
def test_default_blas_ldflags(
    mock_std_lib_dirs, mock_check_mkl_openmp, cxx_search_dirs, working_cxx
):
    cxx_search_dirs, expected_blas_ldflags, enabled_accelerate_framework = (
        cxx_search_dirs
    )
    mock_process = MagicMock()
    if working_cxx:
        error_message = ""
        mock_process.communicate = lambda *args, **kwargs: (cxx_search_dirs, b"")
        mock_process.returncode = 0
    else:
        enabled_accelerate_framework = False
        error_message = "Unsupported argument -print-search-dirs"
        error_message_bytes = error_message.encode(sys.stderr.encoding)
        mock_process.communicate = lambda *args, **kwargs: (b"", error_message_bytes)
        mock_process.returncode = 1

    def patched_compile_tmp(*args, **kwargs):
        def wrapped(test_code, tmp_prefix, flags, try_run, output):
            if len(flags) >= 2 and flags[:2] == ["-framework", "Accelerate"]:
                if enabled_accelerate_framework:
                    return (True, True)
                else:
                    return (False, False, "", "Invalid flags -framework Accelerate")
            else:
                return (True, True)

        return wrapped

    with patch("pytensor.link.c.cmodule.subprocess_Popen", return_value=mock_process):
        with patch.object(
            pytensor.link.c.cmodule.GCC_compiler,
            "try_compile_tmp",
            new_callable=patched_compile_tmp,
        ):
            if working_cxx:
                assert set(default_blas_ldflags().split(" ")) == set(
                    expected_blas_ldflags.split(" ")
                )
            else:
                expected_warning = re.escape(
                    "Pytensor cxx failed to communicate its search dirs. As a consequence, "
                    "it might not be possible to automatically determine the blas link flags to use.\n"
                    f"Command that was run: {config.cxx} -print-search-dirs\n"
                    f"Output printed to stderr: {error_message}"
                )
                with pytest.warns(
                    UserWarning,
                    match=expected_warning,
                ):
                    assert default_blas_ldflags() == ""


def test_default_blas_ldflags_no_cxx():
    with pytensor.config.change_flags(cxx=""):
        assert default_blas_ldflags() == ""


@pytest.fixture()
def windows_conda_libs(blas_libs):
    libraries = []
    with tempfile.TemporaryDirectory() as d:
        subdir = Path(d) / "Library" / "bin"
        subdir.mkdir(exist_ok=True, parents=True)
        flags = f'-L"{subdir}"'
        for lib in blas_libs:
            if lib == "vecLib_placeholder":
                flags = ""
                break
            lib_path = subdir / f"{lib}.dll"
            lib_path.write_bytes(b"1")
            libraries.append(lib_path)
            flags += f" -l{lib}"
        if "gomp" in blas_libs and "mkl_gnu_thread" not in blas_libs:
            flags += " -fopenmp"
        if len(blas_libs) == 0:
            flags = ""
        yield d, flags


@patch("pytensor.link.c.cmodule.std_lib_dirs", return_value=[])
@patch("pytensor.link.c.cmodule.check_mkl_openmp", return_value=None)
def test_default_blas_ldflags_conda_windows(
    mock_std_lib_dirs, mock_check_mkl_openmp, windows_conda_libs
):
    mock_sys_prefix, expected_blas_ldflags = windows_conda_libs
    mock_process = MagicMock()
    mock_process.communicate = lambda *args, **kwargs: (b"", b"")
    mock_process.returncode = 0

    def patched_compile_tmp(*args, **kwargs):
        def wrapped(test_code, tmp_prefix, flags, try_run, output):
            if len(flags) >= 2 and flags[:2] == ["-framework", "Accelerate"]:
                return (False, False, "", "Invalid flags -framework Accelerate")
            else:
                return (True, True)

        return wrapped

    with patch("sys.platform", "win32"):
        with patch("sys.prefix", mock_sys_prefix):
            with patch(
                "pytensor.link.c.cmodule.subprocess_Popen", return_value=mock_process
            ):
                with patch.object(
                    pytensor.link.c.cmodule.GCC_compiler,
                    "try_compile_tmp",
                    new_callable=patched_compile_tmp,
                ):
                    assert set(default_blas_ldflags().split(" ")) == set(
                        expected_blas_ldflags.split(" ")
                    )


@patch(
    "os.listdir", return_value=["mkl_core.1.dll", "mkl_rt.1.0.dll", "mkl_rt.1.1.lib"]
)
@patch("sys.platform", "win32")
def test_patch_ldflags(listdir_mock):
    mkl_path = Path("some_path")
    flag_list = ["-lm", "-lopenblas", f"-L {mkl_path}", "-l mkl_core", "-lmkl_rt"]
    assert GCC_compiler.patch_ldflags(flag_list) == [
        "-lm",
        "-lopenblas",
        f"-L {mkl_path}",
        '"' + str(mkl_path / "mkl_core.1.dll") + '"',
        '"' + str(mkl_path / "mkl_rt.1.0.dll") + '"',
    ]


@patch(
    "os.listdir",
    return_value=[
        "libopenblas.so",
        "libm.a",
        "mkl_core.1.dll",
        "mkl_rt.1.0.dll",
        "mkl_rt.1.1.dll",
    ],
)
@pytest.mark.parametrize("platform", ["win32", "linux", "darwin"])
def test_linking_patch(listdir_mock, platform):
    libs = ["openblas", "m", "mkl_core", "mkl_rt"]
    lib_dirs = ['"mock_dir"']
    with patch("sys.platform", platform):
        if platform == "win32":
            assert GCC_compiler.linking_patch(lib_dirs, libs) == [
                "-lopenblas",
                "-lm",
                '"' + str(Path(lib_dirs[0].strip('"')) / "mkl_core.1.dll") + '"',
                '"' + str(Path(lib_dirs[0].strip('"')) / "mkl_rt.1.1.dll") + '"',
            ]
        else:
            GCC_compiler.linking_patch(lib_dirs, libs) == [
                "-lopenblas",
                "-lm",
                "-lmkl_core",
                "-lmkl_rt",
            ]


@config.change_flags(on_opt_error="raise", on_shape_error="raise")
def _f_build_cache_race_condition(factor):
    # Some of the caching issues arise during constant folding within the
    # optimization passes, so we need these config changes to prevent the
    # exceptions from being caught
    a = pt.vector()
    f = pytensor.function([a], factor * a, mode="CVM")
    return f(np.array([1], dtype=config.floatX))


def test_cache_race_condition():
    with tempfile.TemporaryDirectory() as dir_name:
        ctx = multiprocessing.get_context()
        compiledir_prop = pytensor.config._config_var_dict["compiledir"]

        # The module cache must (initially) be `None` for all processes so that
        # `ModuleCache.refresh` is called
        with (
            patch.object(compiledir_prop, "val", dir_name, create=True),
            patch.object(pytensor.link.c.cmodule, "_module_cache", None),
        ):
            assert pytensor.config.compiledir == dir_name

            num_procs = 30
            rng = np.random.default_rng(209)

            for i in range(10):
                # A random, constant input to prevent caching between runs
                factor = rng.random()
                procs = [
                    ctx.Process(target=_f_build_cache_race_condition, args=(factor,))
                    for i in range(num_procs)
                ]
                for proc in procs:
                    proc.start()
                for proc in procs:
                    proc.join()

                assert not any(
                    exit_code != 0 for exit_code in [proc.exitcode for proc in procs]
                )
