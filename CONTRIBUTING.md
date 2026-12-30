# Contributing to hundun

Follow the [development setup](README.md#development) to install the
locked dependencies. Use the [documentation guide](docs/README.md) for
Sphinx and the [release guide](docs/releasing.md) for publishing.

## Commit messages

Keep each commit focused on one change. Start the subject with a Gitmoji
emoji and an imperative English description. Include regression tests with
a fix. For a change in numerical results, explain the earlier behavior
and the new convention in the body.

- `✅ Check sample timing in one-way coupling`
- `🐛 Include the final pair in autocorrelation estimates`
- `📝 Explain how to select an embedding delay`

To see the emoji guide when writing a commit in your editor, optionally
run this command from the repository root.

```sh
git config --local commit.template .gitmessage
```

The [template](.gitmessage) is local to this checkout. Use
`git config --local --unset commit.template` to remove the setting.
