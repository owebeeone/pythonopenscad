# Release Process

## Stable release 2.3.0

Use `gearu plan 2.3.0` for the release review. The package and Gearu both
use `2.3.0`. The GitHub release workflow publishes the wheel and source
archive when a GitHub Release is published. Local validation does not publish.

The live workzone contains preserved local experiments. Do not run a release
or build uploadable distributions directly from that dirty checkout. Create
a separate review snapshot first, using Python 3.12 from the workzone:

```powershell
./.venv/Scripts/python.exe pythonopenscad/tools/stage_release.py --output artifacts/release-review/candidate
gearu plan 2.3.0 --repo artifacts/release-review/candidate
```

The snapshot has the original Git history and a local preparation commit;
the workzone root/member indexes and HEADs are unchanged. Only tracked files
and an explicit list of release additions are copied. The unfinished untracked `m3d_util.py` and generated
`my_model.scad` are not copied, and build exclusions protect both distributions.
The root migration audit, environment and workzone scripts are outside package
scope. `release.patch` contains the complete reviewable release change.

From the clean snapshot, run the exact checks listed by Gearu:

```powershell
uv run --locked --extra test --python 3.10 python -m pytest -q
uv build --out-dir dist
uv run --locked --extra test --python 3.10 python tools/check_release.py dist
```

`uv build` builds the wheel from the sdist. The checker audits both archives,
checks metadata, rejects local paths/experiments, installs the wheel into a fresh
environment with Manifold 4.0.0, proves imports resolve under that environment,
and runs the headless tests including the original 17-context gallery and STL
round-trip checks. Outputs include archive listings and JUnit test results.
The GUI test is opt-in (`pytest -m gui`) and is not part of release checks.

Before an actual Gearu release, review and land only the candidate's release
changes on a clean master checkout. Keep experiments separate. Gearu's plan
does not execute checks; the commands above do. No tag or publication is needed
to review the candidate artifacts. See MANIFOLD4.md for intentional API gaps.

## Updating the private path converter

Edit the canonical sources in a local `pythonopenscad-path` checkout, then
synchronize the private copy before reviewing the Python OpenSCAD change.

```sh
python tools/sync_path_vendor.py /path/to/pythonopenscad-path
python tools/sync_path_vendor.py /path/to/pythonopenscad-path --check
```

Review the canonical change and the corresponding files under
`src/pythonopenscad/_path_import` together. If the converter's dependencies change,
update the corresponding entries in `pyproject.toml` and refresh `uv.lock`.
The regular Python OpenSCAD wheel and source archive carry the private copy.
Release builds use the checked-in files and need no checkout of the converter
repository or separate converter release. The release checker runs the SVG and DXF
import tests against an installed wheel.

<!-- gearu:release:start -->
## Gearu Release Process

Gearu prepares and verifies the repository, creates an immutable tag, and can
create the GitHub Release that starts this repository's publication workflow.
It does not publish directly to package registries.

Full documentation: <https://owebeeone.github.io/gearu/>

### Install

Install the released tool with:

```sh
uv tool install gearu
```

Upgrade an existing installation with:

```sh
uv tool upgrade gearu
```

To test the unreleased `main` branch, install it directly from its repository:

```sh
uv tool install git+https://github.com/owebeeone/gearu.git
```

Verify the installation with `gearu --version`.

### Preconditions

- Read `gearu.toml` and this repository's release workflow. If the repository
  releases several packages independently, each release line has its own
  configuration file; pass it to every `plan` and `release` command with
  `--config PATH`.
- Choose an explicit release version or an explicit major, minor, or patch bump.
  Gearu does not infer release intent from commits.
- Use a clean checkout on the branch configured by `project.branch`.
- Synchronize configured release and source branches with their remote.
- Release required cross-repository dependencies first.
- Install and authenticate `gh` before requesting GitHub Release creation.

### Plan

Always inspect the read-only plan first:

```sh
gearu plan VERSION
```

Or ask Gearu to select the next version:

```sh
gearu plan --bump patch
gearu plan --bump minor
gearu plan --bump major
```

Gearu compares configured package versions with valid local and remote release
tags, then bumps the highest version. It reads remote tags directly and does not
fetch or create local tags while planning.

For a release candidate, use a numbered version such as `1.2.3-rc.1`.

Override a configured dependency tag only when the release intentionally uses a
different version:

```sh
gearu plan VERSION --dependency-tag DEPENDENCY=TAG
```

### Prepare the Local Release

After reviewing the plan:

```sh
gearu release VERSION
```

The release command can select the version itself:

```sh
gearu release --bump minor
```

This recalculates the next version at release time. To lock the version reviewed
in a prior bump plan, pass that plan's reported `VERSION` explicitly.

Gearu builds and tests in a temporary worktree. Only a successful candidate is
applied to the local release branch and tagged. This step does not change a
remote repository.

### Push and Create the GitHub Release

Push the exact release commit and tag atomically:

```sh
gearu release VERSION --push
```

Create the GitHub Release after that push:

```sh
gearu release VERSION --push --github-release
```

The final command starts workflows listening for `release.published`, including
package publication and documentation deployment where configured.

### Recovery

- If candidate checks fail, fix the problem and rerun; the normal checkout is
  left unchanged.
- If local preparation succeeds, rerun the same version with `--push`.
- If the push succeeds but GitHub Release creation fails, rerun with
  `--push --github-release`.
- If released contents must change, use a new patch or release-candidate version.
  Never move or replace the existing tag.
- If only a publication workflow fails, repair and rerun that workflow for the
  same GitHub Release.
<!-- gearu:release:end -->
