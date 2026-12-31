# Release Process

## Verify the bundled geometry releases

Run these checks in the primary PythonOpenSCAD checkout on a clean master.
Gearu and GitHub publication both download the tagged Path and Lofter source
archives and verify their commit IDs, source hashes and licenses against the
checked-in copies before building. Ordinary builds use the bundled sources
offline. The wheel checker compares both distributions with those files,
then renders a factory sweep without standalone Path or Lofter installed.

~~~sh
python tools/sync_geometry.py --check
uv run --locked --extra test --python 3.10 python -m pytest -q
uv build --out-dir dist
uv run --locked --extra test --python 3.10 python tools/check_release.py dist
~~~

To upgrade, review the upstream tag and dependencies. Update the tag, commit
and digest in `tools/sync_geometry.py`. Compute the digest from the reviewed
Git revision by hashing the concatenation of each selected path in sorted
order (UTF-8), a NUL byte and its raw SHA-256 digest. Include the root LICENSE
and package Python modules. Run `python tools/sync_geometry.py` and review
the resulting changes under `_path_import` and `_lofter`. Refresh project
dependencies and the lockfile if needed. Commit the pins and sources together.

## Documentation website

`.github/workflows/docs.yml` publishes the website whenever `master` is pushed. It
doesn't depend on a PyPI release. To build it locally:

~~~sh
python docs/samples.py       # Runs every sample and records what it prints.
python docs/build_site.py    # Stages the pages in build/site-src.
uv tool run --from mkdocs==1.6.1 --with mkdocs-material==9.7.7 mkdocs build --strict
~~~

`docs/site/anchorscad-viewer.js` is a built copy of the 3D view in `anchorscad-viewer`.
To update it, run `npm run build:embed` there and copy both files from `dist/embed`.

GitHub Pages must be enabled once, under **Settings > Pages > Source: GitHub Actions**.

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
