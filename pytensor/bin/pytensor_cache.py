import argparse
import logging
import os
import shutil
import sys
from pathlib import Path


if sys.platform == "win32":
    config_for_pytensor_cache_script = "cxx=,device=cpu"
    pytensor_flags = (
        os.environ["PYTENSOR_FLAGS"] if "PYTENSOR_FLAGS" in os.environ else ""
    )
    if pytensor_flags:
        pytensor_flags += ","
    pytensor_flags += config_for_pytensor_cache_script
    os.environ["PYTENSOR_FLAGS"] = pytensor_flags

import pytensor
import pytensor.compile.compiledir
from pytensor import config
from pytensor.link.c.basic import get_module_cache
from pytensor.link.utils import clear_generated_src


_logger = logging.getLogger("pytensor.bin.pytensor-cache")


def remove_extra_caches(base_compiledir: Path) -> None:
    """Remove the Numba cache and the generated source files."""
    shutil.rmtree(base_compiledir / "numba", ignore_errors=True)
    clear_generated_src()


def main():
    parser = argparse.ArgumentParser(
        prog="pytensor-cache",
        description="Manage the PyTensor cache. Run without a command to print its location.",
    )
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("list", help="Print the cache contents")
    commands.add_parser("clear", help="Erase the cache")
    commands.add_parser(
        "cleanup", help="Delete keys from older formats or code versions"
    )
    commands.add_parser("purge", help="Force deletion of the cache directory")
    commands.add_parser("unlock", help="Unlock the cache directory")
    commands.add_parser("help", help="Print this help")
    base_parser = commands.add_parser(
        "basecompiledir",
        help="Manage the base compile directory",
        description="Run without a subcommand to print the parent of the cache directory.",
    )
    base_commands = base_parser.add_subparsers(dest="base_command")
    base_commands.add_parser(
        "list", help="Print the contents of the base compile directory"
    )
    base_purge_help = "Remove everything in the base compile directory, including all cache directories"
    base_commands.add_parser("purge", help=base_purge_help, description=base_purge_help)

    args = parser.parse_args()

    if args.command is None:
        print(config.compiledir)
    elif args.command == "help":
        parser.print_help()
        parser.exit()
    elif args.command == "clear":
        # We skip the refresh on module cache creation because the refresh will
        # be done when calling clear afterwards.
        cache = get_module_cache(init_args=dict(do_refresh=False))
        cache.clear(
            unversioned_min_age=-1, clear_base_files=True, delete_if_problem=True
        )

        # Print a warning if some cached modules were not removed, so that the
        # user knows he should manually delete them, or call
        # pytensor-cache purge, # to properly clear the cache.
        items = list(Path(cache.dirname).glob("tmp*"))
        if items:
            _logger.warning(
                "There remain elements in the cache dir that you may "
                f"need to erase manually. The cache dir is:\n  {config.compiledir}\n"
                'You can also call "pytensor-cache purge" to '
                "remove everything from that directory."
            )
            _logger.debug(f"Remaining elements ({len(items)}): {items}")
        remove_extra_caches(config.base_compiledir)

    elif args.command == "list":
        pytensor.compile.compiledir.print_compiledir_content()
    elif args.command == "cleanup":
        pytensor.compile.compiledir.cleanup()
        cache = get_module_cache(init_args=dict(do_refresh=False))
        cache.clear_old()
    elif args.command == "unlock":
        pytensor.compile.compilelock.force_unlock(config.compiledir)
        print("Lock successfully removed!")
    elif args.command == "purge":
        pytensor.compile.compiledir.compiledir_purge()
        remove_extra_caches(config.base_compiledir)
    elif args.command == "basecompiledir":
        if args.base_command is None:
            print(config.base_compiledir)
        elif args.base_command == "list":
            pytensor.compile.compiledir.basecompiledir_ls()
        elif args.base_command == "purge":
            pytensor.compile.compiledir.basecompiledir_purge()


if __name__ == "__main__":
    main()
