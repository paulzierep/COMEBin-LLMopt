"""Environment fixes that must run before torch is imported."""
import getpass
import os
import tempfile


def ensure_inductor_cache_dir() -> None:
    """Set TORCHINDUCTOR_CACHE_DIR when torch could not build its default path.

    torch's default inductor cache path calls getpass.getuser(). That raises
    KeyError when the uid has no passwd entry, which is common in containers
    run with an arbitrary uid (e.g. Galaxy, Kubernetes). In that case use a
    uid-based folder in the temp dir. A value set by the user is kept.
    """
    if os.environ.get('TORCHINDUCTOR_CACHE_DIR'):
        return
    try:
        getpass.getuser()
    except (KeyError, OSError):
        os.environ['TORCHINDUCTOR_CACHE_DIR'] = os.path.join(
            tempfile.gettempdir(), f'torchinductor_uid{os.getuid()}')
