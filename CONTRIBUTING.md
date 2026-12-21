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
4. Add test cases for your contribution (see [test/README.md](test/README.md)).
5. Increase the version numbers in any example’s files and the README.md to the new version that this
   Pull Request would represent. The versioning scheme we use is [SemVer](http://semver.org/). Add your changes to the CHANGELOG.md. Address the issue numbers that you are solving.
4. You may merge the Pull Request in once you have the sign-off of two other developers, or if you
   do not have permission to do that, you may request the second reviewer to merge it for you.

## Testing

Every pull request runs the CI workflow: lint, then the test suite on two Python versions.
The pull request shows one **CI result** check, green only if everything passed; a failed
check says which case and value went wrong. Run the same tests locally first:

```
pip install -e . -r requirements-dev.txt
pytest -n auto --dist loadgroup
```

Do not change the golden files (`test/**/golden_trace*/`) in a pull request; CI rejects
that for pull requests from forks. If your change is meant to change the simulator's output,
leave them as they are and explain in the pull request why the output changes. The
maintainers review the difference and update the golden files themselves.

When the tests on `main` change, open pull requests are tested again against the new tests
before they can be merged. [test/README.md](test/README.md) describes what is tested, how
to read a failure, and the maintainers' steps.
