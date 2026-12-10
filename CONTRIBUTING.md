# Contributing

We work on one shared repo using branches and pull requests. Nobody commits directly to `main`.

1. `git checkout main && git pull`
2. `git checkout -b feature/<short-name>` (e.g. `feature/fp16-inference`)
3. Make changes, then `git add <files>` and `git commit -m "Short, clear message"`
4. `git push -u origin feature/<short-name>`
5. Open a Pull Request into `main` on GitHub; the other person reviews and merges.

Tips
- Pull `main` often to avoid conflicts.
- Clear notebook outputs (or keep them small) before committing.
- Never commit checkpoints, datasets or tokens.
