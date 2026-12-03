"""Resolve the SDK-linked Host adapter built once with TileLang."""

from pathlib import Path

from tilelang.libinfo import find_lib_path


def host_library_path(override=None, *, jetty=False):
    if override is not None:
        return str(Path(override).resolve(strict=True))
    try:
        return find_lib_path("tilelang_ascend_jetty_host" if jetty else "tilelang_ascend_distributed_host")
    except RuntimeError as exc:
        raise RuntimeError(
            f"TileLang was built without the Ascend {'Jetty' if jetty else 'distributed'} Host adapter. "
            "Source the matching CANN set_env.sh and rebuild TileLang with "
            "-DTILELANG_ASCEND_DISTRIBUTED_HOST=ON."
        ) from exc
