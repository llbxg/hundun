# Releasing hundun

## What runs

| Event | Checks | PyPI upload |
| --- | --- | --- |
| Branch push or manual CI run | CI | No |
| Pull request | CI and Benchmark | No |
| Manual Benchmark run | Benchmark | No |
| Tag push alone, draft release or prerelease | No release run | No |
| Published stable GitHub Release in `llbxg/hundun` | CI and Benchmark on the tagged revision | After CI and environment approvals |

[CI](../.github/workflows/ci.yaml) tests Python 3.12–3.15 on Linux,
macOS and Windows. Linux also runs lint, coverage, Sphinx, doctests,
distribution checks and tests against the installed wheel.

[Benchmark](../benchmarks/README.md) reports timing, memory and numerical
differences separately. Publishing does not wait for this workflow.

[Release](../.github/workflows/release.yaml) calls the same CI workflow.
Only release runs upload the tested distributions as a workflow artifact.
The publish job downloads that artifact from the same run and uses PyPI
Trusted Publishing. Only this job can request an OIDC token.

## One-time configuration

1. In the repository settings, create the GitHub environment `pypi`.
   Restrict deployments to release tags and configure required reviewers
   where available. Protect release tags so only maintainers can create
   or change them.
2. In [PyPI's publishing settings for hundun](https://pypi.org/manage/project/hundun/settings/publishing/),
   add a [GitHub Trusted Publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
   with the following values.

   | Field | Value |
   | --- | --- |
   | Owner | `llbxg` |
   | Repository | `hundun` |
   | Workflow filename | `release.yaml` |
   | Environment | `pypi` |

3. Verify the default branch and the revision to be released contain
   the new workflows. Once the old publishing workflow is retired,
   remove the unused `PYPI_API_TOKEN` secret and revoke the old PyPI token
   if no other automation uses it.

## Each release

1. Choose an unpublished stable version such as `0.2.0`. Update
   `__version__` in `hundun/__init__.py`, run `uv lock`, and commit the
   version with any lockfile changes. Review the changes and wait for CI.
2. Create a draft GitHub Release against the reviewed commit. Use a tag
   matching the version exactly, with three numeric components and no
   leading `v`. Check the tag target and release notes before publishing.
3. Publishing the stable release starts verification. CI checks the tag
   against the installed wheel metadata and the names of both archives.
   Review the run and approve the environment deployment if prompted.
4. Check the files and version on [PyPI](https://pypi.org/project/hundun/).
   If publishing fails, check which files already reached PyPI before
   retrying. Published filenames cannot be reused.
