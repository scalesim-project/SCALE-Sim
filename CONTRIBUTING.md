# Contributing

We are happy for your contributions and would love to merge new features into our stable codebase. To ensure continuity within the project, please consider the following workflow.

When contributing to this repository, please first discuss the change you wish to make via issue,
email, or any other method with the owners of this repository before making a change.

## Pull Request Process

1. Ensure any install or build dependencies are removed before the end of the layer when doing a
   build. Please do not commit temporary files to the repo.
2. Update the documentation in the documentation/-folder with details of changes to the interface, this includes new environment
   variables, exposed ports, useful file locations and container parameters.
3. Add a tutorial how to use your new feature in form of a jupyter notebook to the documentation, as well. This makes sure that others can use your code!
4. Add test cases to our unit test system for your contribution.
5. Increase the version numbers in any example’s files and the README.md to the new version that this
   Pull Request would represent. The versioning scheme we use is [SemVer](http://semver.org/). Add your changes to the CHANGELOG.md. Address the issue numbers that you are solving.
4. You may merge the Pull Request in once you have the sign-off of two other developers, or if you
   do not have permission to do that, you may request the second reviewer to merge it for you.

## Testing

Every pull request runs lint, the test suite on Python 3.11 and 3.14, and one CI job per
optional feature. The pull request shows one **CI result** check, green only if every job
passed. A failing test tells you which case failed and which value differed.

Run the same tests locally before opening a pull request.

```
pip install -e . -r requirements-dev.txt
pytest -n auto --dist loadgroup
```

Leave the golden files (`test/**/golden_trace*/`) unchanged. CI rejects pull requests
from forks that change them. If your change is meant to affect the simulator's output,
explain why in the pull request. The maintainers review the differences and update the
golden files themselves.

When the tests on `main` change, open pull requests must pass the new tests before they
can be merged. See [test/README.md](test/README.md) for what is tested, how to read a
failure and the steps for maintainers.
