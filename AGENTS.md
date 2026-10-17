# AGENTS.md

## Commit messages

Use [gitmoji](https://gitmoji.dev/) for every commit message. Begin the
subject with one gitmoji that describes the primary purpose of the change,
followed by a space and a concise, imperative summary. Prefer the Unicode
emoji; the corresponding gitmoji shortcode is also acceptable.

Format: `<gitmoji> <imperative summary>`

Choose the emoji by the nature of the change, rather than the file extension.
Common choices for this repository are:

| Gitmoji                 | Use in this repository                 |
| ----------------------- | -------------------------------------- |
| ✨ `:sparkles:`         | New features and analysis workflows.   |
| 🐛 `:bug:`              | Bug fixes.                             |
| ⚡️ `:zap:`              | Performance improvements.              |
| ♻️ `:recycle:`          | Refactoring without changing behavior. |
| 📝 `:memo:`             | Documentation and tutorials.           |
| ✅ `:white_check_mark:` | Tests.                                 |
| 🎨 `:art:`              | Source formatting and organization.    |
| 🔧 `:wrench:`           | Build or tool configuration.           |
| 🚚 `:truck:`            | Moving or renaming files.              |
| 🍱 `:bento:`            | Figures and other assets.              |
| 🔥 `:fire:`             | Removing obsolete code or content.     |

Examples:

```text
⚡️ Batch spatial embedding updates across samples
🐛 Preserve observation alignment when loading benchmark results
📝 Add the ovarian cancer STAMP comparison tutorial
📝 Document the gitmoji commit convention
```

Keep commits focused on a coherent change. If a change needs explanation,
add a blank line after the subject and use the body to explain its purpose
and relevant validation. Consult the gitmoji guide for changes not covered
above; do not require a gitmoji CLI or hook to follow this convention.

## Compatibility

- Do not add compatibility shims unless backward compatibility is explicitly
  required.
- Prefer one clear current configuration path over aliases for obsolete paths.
- Load pretrained checkpoints strictly unless a documented migration is being
  implemented.
- Changes to batch dictionaries, task interfaces, or checkpoint structure are
  public interface changes and require tests.
