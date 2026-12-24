"""Checksum the files exchanged between Stage 1 jobs."""

import hashlib


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_files(directory):
    manifest = directory / "SHA256SUMS"
    files = sorted(path for path in directory.rglob("*") if path.is_file() and path != manifest)
    if any(not path.resolve().is_relative_to(directory.resolve()) for path in files):
        raise ValueError(f"{directory.name}: file outside artifact")
    return files


def seal_artifact(directory):
    files = artifact_files(directory)
    (directory / "SHA256SUMS").write_text(
        "".join(f"{sha(path)}  {path.relative_to(directory).as_posix()}\n" for path in files)
    )


def verify_artifact(directory):
    paths = {path.relative_to(directory).as_posix(): path for path in artifact_files(directory)}
    expected = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name in expected:
            raise ValueError(f"{directory.name}: duplicate checksum entry {name!r}")
        expected[name] = digest
    if expected.keys() != paths.keys():
        raise ValueError(f"{directory.name}: files differ from SHA256SUMS")
    for name, path in paths.items():
        if sha(path) != expected[name]:
            raise ValueError(f"{directory.name}: checksum mismatch for {name}")
