"""Install the Agent Skills instructions shipped with hf-aws."""

from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

from hf_aws.errors import AwsError

SKILL = Path("hf-aws", "SKILL.md")


def skill_path() -> Path:
    source = Path(__file__).resolve().parents[2] / "skills" / SKILL
    if source.is_file():
        return source

    package = distribution("hf-aws")
    for entry in package.files or ():
        if entry.parts[-2:] == SKILL.parts and (path := entry.locate()).is_file():
            return path
    raise AwsError("The installed hf-aws package is missing its bundled skill")


def install_skill(*, user_scope: bool, force: bool) -> Path:
    root = Path.home() if user_scope else Path.cwd()
    target = root / ".agents" / "skills" / SKILL
    content = skill_path().read_bytes()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        pending = Path(staging) / target.name
        pending.write_bytes(content)
        if force:
            pending.replace(target)
        else:
            try:
                target.hardlink_to(pending)
            except FileExistsError:
                if target.read_bytes() != content:
                    raise AwsError(
                        f"A different skill already exists at {target}. Use --force to replace it."
                    ) from None
    return target
